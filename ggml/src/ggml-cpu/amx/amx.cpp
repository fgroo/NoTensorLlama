#include "amx.h"
#include "common.h"
#include "mmq.h"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "traits.h"

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <cstdlib>
#include <cstring>
#include <memory>

// [hw-prune R-29] #if defined(__AMX_INT8__) && defined(__AVX512VNNI__)

// [hw-prune R-29] // AMX type_trais
// [hw-prune R-29] namespace ggml::cpu::amx {
// [hw-prune R-29] class tensor_traits : public ggml::cpu::tensor_traits {
// [hw-prune R-29]     bool work_size(int /* n_threads */, const struct ggml_tensor * op, size_t & size) override {
// [hw-prune R-29]         size = ggml_backend_amx_desired_wsize(op);
// [hw-prune R-29]         return true;
// [hw-prune R-29]     }

// [hw-prune R-29]     bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
// [hw-prune R-29]         if (op->op == GGML_OP_MUL_MAT) {
// [hw-prune R-29]             ggml_backend_amx_mul_mat(params, op);
// [hw-prune R-29]             return true;
// [hw-prune R-29]         }
// [hw-prune R-29]         return false;
// [hw-prune R-29]     }
// [hw-prune R-29] };

// [hw-prune R-29] static ggml::cpu::tensor_traits * get_tensor_traits(ggml_backend_buffer_t, struct ggml_tensor *) {
// [hw-prune R-29]     static tensor_traits traits;
// [hw-prune R-29]     return &traits;
// [hw-prune R-29] }
// [hw-prune R-29] }  // namespace ggml::cpu::amx

// [hw-prune R-29] // AMX buffer interface
// [hw-prune R-29] static void ggml_backend_amx_buffer_free_buffer(ggml_backend_buffer_t buffer) {
// [hw-prune R-29]     free(buffer->context);
// [hw-prune R-29] }

// [hw-prune R-29] static void * ggml_backend_amx_buffer_get_base(ggml_backend_buffer_t buffer) {
// [hw-prune R-29]     return (void *) (buffer->context);
// [hw-prune R-29] }

// [hw-prune R-29] static enum ggml_status ggml_backend_amx_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
// [hw-prune R-29]     tensor->extra = (void *) ggml::cpu::amx::get_tensor_traits(buffer, tensor);

// [hw-prune R-29]     GGML_UNUSED(buffer);
// [hw-prune R-29]     return GGML_STATUS_SUCCESS;
// [hw-prune R-29] }

// [hw-prune R-29] static void ggml_backend_amx_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
// [hw-prune R-29]                                                   uint8_t value, size_t offset, size_t size) {
// [hw-prune R-29]     memset((char *) tensor->data + offset, value, size);

// [hw-prune R-29]     GGML_UNUSED(buffer);
// [hw-prune R-29] }

// [hw-prune R-29] static void ggml_backend_amx_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
// [hw-prune R-29]                                                const void * data, size_t offset, size_t size) {
// [hw-prune R-29]     if (qtype_has_amx_kernels(tensor->type)) {
// [hw-prune R-29]         GGML_LOG_DEBUG("%s: amx repack tensor %s of type %s\n", __func__, tensor->name, ggml_type_name(tensor->type));
// [hw-prune R-29]         ggml_backend_amx_convert_weight(tensor, data, offset, size);
// [hw-prune R-29]     } else {
// [hw-prune R-29]         memcpy((char *) tensor->data + offset, data, size);
// [hw-prune R-29]     }

// [hw-prune R-29]     GGML_UNUSED(buffer);
// [hw-prune R-29] }

// [hw-prune R-29] /*
// [hw-prune R-29] // need to figure what we need to do with buffer->extra.
// [hw-prune R-29] static void ggml_backend_amx_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
// [hw-prune R-29]     GGML_ASSERT(!qtype_has_amx_kernels(tensor->type));
// [hw-prune R-29]     memcpy(data, (const char *)tensor->data + offset, size);

// [hw-prune R-29]     GGML_UNUSED(buffer);
// [hw-prune R-29] }

// [hw-prune R-29] static bool ggml_backend_amx_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
// [hw-prune R-29]     if (ggml_backend_buffer_is_host(src->buffer)) {
// [hw-prune R-29]         if (qtype_has_amx_kernels(src->type)) {
// [hw-prune R-29]             ggml_backend_amx_convert_weight(dst, src->data, 0, ggml_nbytes(dst));
// [hw-prune R-29]         } else {
// [hw-prune R-29]             memcpy(dst->data, src->data, ggml_nbytes(src));
// [hw-prune R-29]         }
// [hw-prune R-29]         return true;
// [hw-prune R-29]     }
// [hw-prune R-29]     return false;

// [hw-prune R-29]     GGML_UNUSED(buffer);
// [hw-prune R-29] }
// [hw-prune R-29] */

// [hw-prune R-29] static void ggml_backend_amx_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
// [hw-prune R-29]     memset(buffer->context, value, buffer->size);
// [hw-prune R-29] }

// [hw-prune R-29] static ggml_backend_buffer_i ggml_backend_amx_buffer_interface = {
// [hw-prune R-29]     /* .free_buffer     = */ ggml_backend_amx_buffer_free_buffer,
// [hw-prune R-29]     /* .get_base        = */ ggml_backend_amx_buffer_get_base,
// [hw-prune R-29]     /* .init_tensor     = */ ggml_backend_amx_buffer_init_tensor,
// [hw-prune R-29]     /* .memset_tensor   = */ ggml_backend_amx_buffer_memset_tensor,
// [hw-prune R-29]     /* .set_tensor      = */ ggml_backend_amx_buffer_set_tensor,
// [hw-prune R-29]     /* .get_tensor      = */ nullptr,
// [hw-prune R-29]     /* .set_tensor_2d   = */ nullptr,
// [hw-prune R-29]     /* .get_tensor_2d   = */ nullptr,
// [hw-prune R-29]     /* .cpy_tensor      = */ nullptr,
// [hw-prune R-29]     /* .clear           = */ ggml_backend_amx_buffer_clear,
// [hw-prune R-29]     /* .reset           = */ nullptr,
// [hw-prune R-29]     /* .set_tensor_n    = */ NULL,
// [hw-prune R-29]     /* .get_tensor_n    = */ NULL,
// [hw-prune R-29]     /* .cpy_tensor_n    = */ NULL,
// [hw-prune R-29] };

// [hw-prune R-29] static const char * ggml_backend_amx_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
// [hw-prune R-29]     return "AMX";

// [hw-prune R-29]     GGML_UNUSED(buft);
// [hw-prune R-29] }

// [hw-prune R-29] static ggml_backend_buffer_t ggml_backend_amx_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
// [hw-prune R-29]     void * data = ggml_aligned_malloc(size);
// [hw-prune R-29]     if (data == NULL) {
// [hw-prune R-29]         fprintf(stderr, "%s: failed to allocate buffer of size %zu\n", __func__, size);
// [hw-prune R-29]         return NULL;
// [hw-prune R-29]     }

// [hw-prune R-29]     return ggml_backend_buffer_init(buft, ggml_backend_amx_buffer_interface, data, size);
// [hw-prune R-29] }

// [hw-prune R-29] static size_t ggml_backend_amx_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
// [hw-prune R-29]     return TENSOR_ALIGNMENT;

// [hw-prune R-29]     GGML_UNUSED(buft);
// [hw-prune R-29] }

// [hw-prune R-29] namespace ggml::cpu::amx {
// [hw-prune R-29] class extra_buffer_type : ggml::cpu::extra_buffer_type {
// [hw-prune R-29]     bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {
// [hw-prune R-29]         if (op->op != GGML_OP_MUL_MAT) {
// [hw-prune R-29]             return false;
// [hw-prune R-29]         }
// [hw-prune R-29]         auto * src0 = op->src[0];
// [hw-prune R-29]         auto * src1 = op->src[1];

// [hw-prune R-29]         if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
// [hw-prune R-29]             return false;
// [hw-prune R-29]         }
// [hw-prune R-29]         if (!src0->buffer || src0->buffer->buft != ggml_backend_amx_buffer_type()) {
// [hw-prune R-29]             return false;
// [hw-prune R-29]         }
// [hw-prune R-29]         if (src1->buffer && !ggml_backend_buft_is_host(src1->buffer->buft)) {
// [hw-prune R-29]             return false;
// [hw-prune R-29]         }
// [hw-prune R-29]         if (op->ne[0] % (TILE_N * 2)) {
// [hw-prune R-29]             return false;
// [hw-prune R-29]         }
// [hw-prune R-29]         int alignment;
// [hw-prune R-29]         switch (src0->type) {
// [hw-prune R-29]             case GGML_TYPE_Q4_0:
// [hw-prune R-29]             case GGML_TYPE_Q4_1:
// [hw-prune R-29]             case GGML_TYPE_Q8_0:
// [hw-prune R-29]                 alignment = TILE_K;
// [hw-prune R-29]                 break;
// [hw-prune R-29]             case GGML_TYPE_Q4_K:
// [hw-prune R-29]             case GGML_TYPE_Q5_K:
// [hw-prune R-29]             case GGML_TYPE_Q6_K:
// [hw-prune R-29]             case GGML_TYPE_IQ4_XS:
// [hw-prune R-29]                 alignment = 256; // QK_K
// [hw-prune R-29]                 break;
// [hw-prune R-29]             case GGML_TYPE_F16:
// [hw-prune R-29]                 alignment = 16;
// [hw-prune R-29]                 break;
// [hw-prune R-29]             default:
// [hw-prune R-29]                 return false;
// [hw-prune R-29]         }
// [hw-prune R-29]         if (src0->ne[0] % alignment) {
// [hw-prune R-29]             return false;
// [hw-prune R-29]         }
// [hw-prune R-29]         if (src1->type != GGML_TYPE_F32) {
// [hw-prune R-29]             return false;
// [hw-prune R-29]         }
// [hw-prune R-29]         return true;
// [hw-prune R-29]     }

// [hw-prune R-29]     ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
// [hw-prune R-29]         if (op->op == GGML_OP_MUL_MAT && op->src[0]->buffer &&
// [hw-prune R-29]             op->src[0]->buffer->buft == ggml_backend_amx_buffer_type()) {
// [hw-prune R-29]             return (ggml::cpu::tensor_traits *) op->src[0]->extra;
// [hw-prune R-29]         }

// [hw-prune R-29]         return nullptr;
// [hw-prune R-29]     }
// [hw-prune R-29] };
// [hw-prune R-29] }  // namespace ggml::cpu::amx

// [hw-prune R-29] static size_t ggml_backend_amx_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
// [hw-prune R-29]     return ggml_backend_amx_get_alloc_size(tensor);

// [hw-prune R-29]     GGML_UNUSED(buft);
// [hw-prune R-29] }

// [hw-prune R-29] #define ARCH_GET_XCOMP_PERM     0x1022
// [hw-prune R-29] #define ARCH_REQ_XCOMP_PERM     0x1023
// [hw-prune R-29] #define XFEATURE_XTILECFG       17
// [hw-prune R-29] #define XFEATURE_XTILEDATA      18

// [hw-prune R-29] static bool ggml_amx_init() {
// [hw-prune R-29] #if defined(__linux__)
// [hw-prune R-29]     if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)) {
// [hw-prune R-29]         fprintf(stderr, "AMX is not ready to be used!\n");
// [hw-prune R-29]         return false;
// [hw-prune R-29]     }
// [hw-prune R-29]     return true;
// [hw-prune R-29] #elif defined(_WIN32)
// [hw-prune R-29]     return true;
// [hw-prune R-29] #else
// [hw-prune R-29]     return false;
// [hw-prune R-29] #endif
// [hw-prune R-29] }

// [hw-prune R-29] ggml_backend_buffer_type_t ggml_backend_amx_buffer_type() {
// [hw-prune R-29]     static struct ggml_backend_buffer_type ggml_backend_buffer_type_amx = {
// [hw-prune R-29]         /* .iface = */ {
// [hw-prune R-29]                         /* .get_name            = */ ggml_backend_amx_buffer_type_get_name,
// [hw-prune R-29]                         /* .alloc_buffer        = */ ggml_backend_amx_buffer_type_alloc_buffer,
// [hw-prune R-29]                         /* .alloc_buffer_n      = */ nullptr,
// [hw-prune R-29]                         /* .get_alignment       = */ ggml_backend_amx_buffer_type_get_alignment,
// [hw-prune R-29]                         /* .get_max_size        = */ nullptr,  // defaults to SIZE_MAX
// [hw-prune R-29]                         /* .get_alloc_size      = */ ggml_backend_amx_buffer_type_get_alloc_size,
// [hw-prune R-29]                         /* .get_alloc_size_n    = */ NULL,
// [hw-prune R-29]                         /* .is_host             = */ nullptr,
// [hw-prune R-29]                         },
// [hw-prune R-29]         /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
// [hw-prune R-29]         /* .context = */ new ggml::cpu::amx::extra_buffer_type(),
// [hw-prune R-29]     };

// [hw-prune R-29]     if (!ggml_amx_init()) {
// [hw-prune R-29]         return nullptr;
// [hw-prune R-29]     }

// [hw-prune R-29]     return &ggml_backend_buffer_type_amx;
// [hw-prune R-29] }

// [hw-prune R-29] #endif  // defined(__AMX_INT8__) && defined(__AVX512VNNI__)
