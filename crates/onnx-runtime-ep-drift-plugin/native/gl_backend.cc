#include "drift_backend.h"

#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "backend_internal.h"
#include "ml_drift/gl/egl_environment.h"
#include "ml_drift/gl/gl_errors.h"
#include "ml_drift/gl/gl_inference_context.h"
#include "ml_drift/gl/portable_gl31.h"

namespace nxrt_drift {
namespace {

// Keep EGL work on one private thread. Inference contexts and their GL
// resources can then outlive the client thread that compiled the model.
class GlWorker {
 public:
  GlWorker() : thread_([this] { Work(); }) {}

  ~GlWorker() {
    {
      const std::lock_guard guard(mutex_);
      stopping_ = true;
    }
    pending_.notify_one();
    thread_.join();
  }

  template <typename Function>
  void Invoke(Function function) {
    Job<Function> task(function);
    std::unique_lock lock(mutex_);
    available_.wait(lock, [this] { return task_ == nullptr; });
    task_ = &task;
    pending_.notify_one();
    completed_.wait(lock, [&task] { return task.done; });
    if (task.failure) std::rethrow_exception(task.failure);
  }

 private:
  using Environment = ml_drift::gl::EglEnvironment;

  struct Task {
    bool done = false;
    std::exception_ptr failure;
    virtual void Run(std::unique_ptr<Environment>& environment) = 0;
    virtual ~Task() = default;
  };

  template <typename Function>
  struct Job : Task {
    explicit Job(Function& function) : function(function) {}
    void Run(std::unique_ptr<Environment>& environment) override {
      function(environment);
    }
    Function& function;
  };

  void Work() {
    std::unique_ptr<Environment> environment;
    std::unique_lock lock(mutex_);
    for (;;) {
      pending_.wait(lock, [this] { return stopping_ || task_ != nullptr; });
      if (stopping_) return;
      Task* task = task_;
      lock.unlock();
      try {
        task->Run(environment);
      } catch (...) {
        task->failure = std::current_exception();
      }
      lock.lock();
      task->done = true;
      task_ = nullptr;
      completed_.notify_all();
      available_.notify_one();
    }
  }

  std::mutex mutex_;
  std::condition_variable pending_;
  std::condition_variable completed_;
  std::condition_variable available_;
  Task* task_ = nullptr;
  bool stopping_ = false;
  std::thread thread_;
};

std::shared_ptr<GlWorker> AcquireWorker() {
  static std::mutex mutex;
  static std::weak_ptr<GlWorker> active_worker;
  const std::lock_guard guard(mutex);
  auto worker = active_worker.lock();
  if (!worker) {
    worker = std::make_shared<GlWorker>();
    active_worker = worker;
  }
  return worker;
}

class GlBackend final : public Backend {
 public:
  GlBackend() : worker_(AcquireWorker()) {
    worker_->Invoke([this](auto& environment) {
      if (!environment) {
        std::unique_ptr<ml_drift::gl::EglEnvironment> candidate;
        Check(
            "Create ML Drift EGL environment (provide an EGL display with "
            "OpenGL ES 3.1+)",
            ml_drift::gl::EglEnvironment::NewEglEnvironment(&candidate));
        GLint major = 0;
        GLint minor = 0;
        glGetIntegerv(GL_MAJOR_VERSION, &major);
        glGetIntegerv(GL_MINOR_VERSION, &minor);
        Check("Query ML Drift OpenGL ES version",
              ml_drift::gl::GetOpenGlErrors());
        if (major < 3 || (major == 3 && minor < 1)) {
          throw std::runtime_error("ML Drift requires OpenGL ES 3.1 or later");
        }
        environment = std::move(candidate);
      }
      info_ = environment->gpu_info();
    });
  }

  ~GlBackend() override {
    worker_->Invoke([this](auto&) { inference_.reset(); });
  }

  const ml_drift::GpuInfo& Info() const override { return info_; }

  void Compile(const ml_drift::CreateGpuModelInfo& options,
               ml_drift::GpuModel& model) override {
    worker_->Invoke([&](auto&) {
      auto inference = std::make_unique<ml_drift::gl::GlInferenceContext>();
      Check("Compile ML Drift OpenGL ES graph",
            inference->InitFromGpuModel(options, &model));
      inference_ = std::move(inference);
    });
  }

  void Run(const std::vector<InputPort>& input_ports,
           const std::vector<ml_drift::BHWC>& output_shapes,
           const std::vector<ml_drift::ValueId>& input_ids,
           const std::vector<ml_drift::ValueId>& output_ids,
           const void* const* inputs, float* const* outputs) override {
    worker_->Invoke([&](auto&) {
      for (size_t i = 0; i < input_ids.size(); ++i) {
        const auto& port = input_ports[i];
        auto upload = [&](const auto& tensor) { return inference_->SetInputTensor(input_ids[i], tensor); };
        Check("Upload ML Drift OpenGL ES input",
              port.dtype == ml_drift::DataType::kInt32
                  ? upload(IndexTensor(port.shape, inputs[i]))
                  : upload(InputTensor(port.shape, inputs[i])));
      }
      Check("Execute ML Drift OpenGL ES graph", inference_->AddToQueue());
      glFinish();
      Check("Complete ML Drift OpenGL ES graph",
            ml_drift::gl::GetOpenGlErrors());
      for (size_t i = 0; i < output_ids.size(); ++i) {
        ml_drift::TensorFloat32 tensor;
        tensor.shape = output_shapes[i];
        Check("Read ML Drift OpenGL ES output",
              inference_->GetOutputTensor(output_ids[i], &tensor));
        CopyOutput(output_shapes[i], tensor, outputs[i]);
      }
    });
  }

 private:
  // Drop the EGL thread with the last graph, before the host unloads the
  // backend or process-wide teardown starts destroying graphics libraries.
  std::shared_ptr<GlWorker> worker_;
  ml_drift::GpuInfo info_;
  // GL resources are only accessed on the EGL worker.
  std::unique_ptr<ml_drift::gl::GlInferenceContext> inference_;
};
}  // namespace

std::unique_ptr<Backend> CreateBackend() {
  return std::make_unique<GlBackend>();
}

}  // namespace nxrt_drift

extern "C" const char *nxrt_drift_backend_name() { return "opengl_es"; }
