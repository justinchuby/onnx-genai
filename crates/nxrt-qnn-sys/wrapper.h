/* Wrapper header for generating Qualcomm QAIRT/QNN raw C ABI bindings via bindgen.
 * Pass `-I<QAIRT_SDK_ROOT>/include/QNN` when invoking regenerate-bindings.sh.
 * Proprietary Qualcomm SDK headers are intentionally not vendored in this repository.
 */
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "QnnCommon.h"
#include "QnnTypes.h"
#include "QnnLog.h"
#include "QnnBackend.h"
#include "QnnDevice.h"
#include "QnnContext.h"
#include "QnnGraph.h"
#include "QnnTensor.h"
#include "QnnMem.h"
#include "QnnError.h"
#include "QnnSignal.h"
#include "QnnProfile.h"
#include "QnnProperty.h"
#include "QnnOpDef.h"
#include "QnnInterface.h"

#include "HTP/QnnHtpCommon.h"
#include "HTP/QnnHtpContext.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpGraph.h"
#include "HTP/QnnHtpMem.h"
#include "HTP/QnnHtpPerfInfrastructure.h"

#include "GPU/QnnGpuCommon.h"
#include "GPU/QnnGpuBackend.h"
#include "GPU/QnnGpuContext.h"
#include "GPU/QnnGpuGraph.h"
#include "GPU/QnnGpuMem.h"

#include "System/QnnSystemCommon.h"
#include "System/QnnSystemContext.h"
#include "System/QnnSystemInterface.h"
