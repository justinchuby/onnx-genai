#ifndef NXRT_ML_DRIFT_BACKEND_INTERNAL_H_
#define NXRT_ML_DRIFT_BACKEND_INTERNAL_H_

#include <memory>
#include <vector>

#include "absl/status/status.h"
#include "ml_drift/common/gpu_info.h"
#include "ml_drift/common/gpu_model.h"
#include "ml_drift/common/shape.h"
#include "ml_drift/common/tensor.h"

namespace nxrt_drift {

struct InputPort {
  ml_drift::BHWC shape;
  ml_drift::DataType dtype = ml_drift::DataType::kFloat32;
};

class Backend {
public:
  virtual ~Backend() = default;
  virtual const ml_drift::GpuInfo &Info() const = 0;
  virtual void Compile(const ml_drift::CreateGpuModelInfo &,
                       ml_drift::GpuModel &) = 0;
  virtual void Run(const std::vector<InputPort> &input_ports,
                   const std::vector<ml_drift::BHWC> &output_shapes,
                   const std::vector<ml_drift::ValueId> &input_ids,
                   const std::vector<ml_drift::ValueId> &output_ids,
                   const void *const *inputs, float *const *outputs) = 0;
};

// Each shared library links exactly one implementation of CreateBackend.
std::unique_ptr<Backend> CreateBackend();
void Check(const char *action, const absl::Status &status);
ml_drift::TensorFloat32 InputTensor(const ml_drift::BHWC &shape,
                                    const void *input);
ml_drift::TensorInt32 IndexTensor(const ml_drift::BHWC &shape,
                                  const void *input);
void CopyOutput(const ml_drift::BHWC &shape,
                const ml_drift::TensorFloat32 &tensor, float *output);

} // namespace nxrt_drift
#endif
