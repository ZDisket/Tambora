// The encoder of render/video.h on macOS: VideoToolbox, because no Vulkan driver there has VK_KHR_video_encode_h264. Same stream as video.cpp makes: H.264 High, constant QP 24, one key frame a second, no picture waits for a later one.
#ifdef __APPLE__
#include "render/video.h"
#include <VideoToolbox/VideoToolbox.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
namespace tb {
namespace {
[[noreturn]] void no(const std::string& why) { throw Error(Err::NoDevice, "no video encoding on this graphics card: " + why); }
[[noreturn]] void failed(OSStatus s) { throw Error(Err::Generic, "the video encoder failed (status " + std::to_string(s) + ")"); }
template <class T> struct Ref { // owns a Core Foundation object
    T v = nullptr; Ref() = default; explicit Ref(T x) : v(x) {} ~Ref() { if (v) CFRelease(v); } Ref(const Ref&) = delete; Ref& operator=(const Ref&) = delete; operator T() const { return v; }
};
struct Number : Ref<CFNumberRef> { explicit Number(int x) : Ref(CFNumberCreate(nullptr, kCFNumberIntType, &x)) {} explicit Number(double x) : Ref(CFNumberCreate(nullptr, kCFNumberDoubleType, &x)) {} };
struct Dict : Ref<CFDictionaryRef> { Dict(CFStringRef k, CFTypeRef x) : Ref(CFDictionaryCreate(nullptr, (const void**)&k, &x, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)) {} };
} // namespace

struct Video::Encoder {
    VTCompressionSessionRef session = nullptr; uint32_t w, h, num, den; int64_t n = 0; // pictures so far
    std::mutex m; OSStatus status = noErr; bool out = false, key = false; std::vector<uint8_t> bits, sets[2]; // of the last picture: Annex B, and the parameter sets it was made with

    static void done(void* self, void*, OSStatus s, VTEncodeInfoFlags, CMSampleBufferRef b) { static_cast<Encoder*>(self)->got(s, b); } // on a thread of VideoToolbox
    void got(OSStatus s, CMSampleBufferRef b) {
        std::lock_guard<std::mutex> l(m); out = false; bits.clear(); if ((status = s) != noErr || !b) return;
        const CMBlockBufferRef d = CMSampleBufferGetDataBuffer(b); const size_t size = d ? CMBlockBufferGetDataLength(d) : 0; bits.resize(size); if (!size || (status = CMBlockBufferCopyDataBytes(d, 0, size, bits.data())) != noErr) return;
        for (size_t i = 0; i + 4 <= size;) { uint8_t* p = &bits[i]; const size_t len = size_t(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3]; p[0] = p[1] = p[2] = 0; p[3] = 1; i += 4 + len; } // lengths become start codes
        const CFArrayRef a = CMSampleBufferGetSampleAttachmentsArray(b, false); const void* later = a && CFArrayGetCount(a) ? CFDictionaryGetValue((CFDictionaryRef)CFArrayGetValueAtIndex(a, 0), kCMSampleAttachmentKey_NotSync) : nullptr; key = later != kCFBooleanTrue;
        if (key) for (size_t k = 0; k < 2; k++) { const uint8_t* p = nullptr; size_t len = 0; if ((status = CMVideoFormatDescriptionGetH264ParameterSetAtIndex(CMSampleBufferGetFormatDescription(b), k, &p, &len, nullptr, nullptr)) != noErr) return; std::vector<uint8_t> now(p, p + len); if (sets[k].empty()) sets[k] = std::move(now); else if (now != sets[k]) { status = kVTFormatDescriptionChangeNotSupportedErr; return; } } // the file has them once, at its start
        out = true;
    }
    Encoder(uint32_t w_, uint32_t h_, uint32_t num_, uint32_t den_, uint32_t gop) : w(w_), h(h_), num(num_), den(den_) {
        const Dict hardware(kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder, kCFBooleanTrue), nv12(kCVPixelBufferPixelFormatTypeKey, Number(int(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)));
        if (const OSStatus s = VTCompressionSessionCreate(nullptr, (int32_t)w, (int32_t)h, kCMVideoCodecType_H264, hardware, nv12, nullptr, done, this, &session)) { session = nullptr; no("VideoToolbox does not take " + std::to_string(w) + " x " + std::to_string(h) + " pictures (status " + std::to_string(s) + ")"); }
        const auto set = [&](CFStringRef k, CFTypeRef v) { return VTSessionSetProperty(session, k, v) == noErr; };
        if (!set(kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_H264_High_AutoLevel)) no("H.264 High with 8 bit is missing");
        if (!set(kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse)) no("it cannot do without pictures that wait for later ones"); // the file has no composition times
        const Number qp(24); if (!set(kVTCompressionPropertyKey_MinAllowedFrameQP, qp) || !set(kVTCompressionPropertyKey_MaxAllowedFrameQP, qp)) no("it has no constant quality"); // 24: see video.cpp
        if (!set(kVTCompressionPropertyKey_ColorPrimaries, kCVImageBufferColorPrimaries_ITU_R_709_2) || !set(kVTCompressionPropertyKey_TransferFunction, kCVImageBufferTransferFunction_ITU_R_709_2) || !set(kVTCompressionPropertyKey_YCbCrMatrix, kCVImageBufferYCbCrMatrix_ITU_R_709_2)) no("it cannot mark its pictures as BT.709");
        set(kVTCompressionPropertyKey_H264EntropyMode, kVTH264EntropyMode_CABAC); set(kVTCompressionPropertyKey_RealTime, kCFBooleanFalse); set(kVTCompressionPropertyKey_MaxKeyFrameInterval, Number((int)gop)); set(kVTCompressionPropertyKey_ExpectedFrameRate, Number(double(num) / den));
    }
    ~Encoder() { if (session) { VTCompressionSessionInvalidate(session); CFRelease(session); } }

    // nv12: rows of `stride` bytes, brightness in `rows` of them, then the colours ; null: a grey picture
    void put(const uint8_t* nv12, size_t stride, size_t rows, bool wantKey) {
        CVPixelBufferRef im = nullptr; const CVPixelBufferPoolRef pool = VTCompressionSessionGetPixelBufferPool(session); if (const CVReturn r = pool ? CVPixelBufferPoolCreatePixelBuffer(nullptr, pool, &im) : kCVReturnInvalidPoolAttributes) failed(r); const Ref<CVPixelBufferRef> hold(im);
        CVBufferSetAttachment(im, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate); CVBufferSetAttachment(im, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate); CVBufferSetAttachment(im, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, kCVAttachmentMode_ShouldPropagate);
        if (const CVReturn r = CVPixelBufferLockBaseAddress(im, 0)) failed(r);
        for (size_t k = 0; k < 2; k++) { uint8_t* to = (uint8_t*)CVPixelBufferGetBaseAddressOfPlane(im, k); const size_t step = CVPixelBufferGetBytesPerRowOfPlane(im, k); const uint8_t* from = nv12 ? nv12 + k * stride * rows : nullptr; for (size_t y = 0; y < h >> k; y++) from ? std::memcpy(to + y * step, from + y * stride, w) : std::memset(to + y * step, 128, w); }
        CVPixelBufferUnlockBaseAddress(im, 0); const Dict asKey(kVTEncodeFrameOptionKey_ForceKeyFrame, wantKey ? kCFBooleanTrue : kCFBooleanFalse);
        { std::lock_guard<std::mutex> l(m); out = false; status = noErr; }
        if (const OSStatus s = VTCompressionSessionEncodeFrame(session, im, CMTimeMake(n * den, (int32_t)num), CMTimeMake(den, (int32_t)num), asKey, nullptr, nullptr)) failed(s);
        n++;
    }
    void take() { // waits for the picture of the last put()
        const OSStatus s = VTCompressionSessionCompleteFrames(session, kCMTimeInvalid); std::lock_guard<std::mutex> l(m); if (s || status) failed(s ? s : status); if (!out) throw Error(Err::Generic, "the video encoder left a picture out");
    }
};

void Video::make(const tbVideoDesc& d, bool test) {
    if (std::getenv("TAMBORA_NO_VIDEO")) no("TAMBORA_NO_VIDEO is set"); // tests of the way without it
    gop_ = (uint32_t)std::clamp(std::lround(double(d.fpsNum) / d.fpsDen), 10l, 120l); enc_ = new Encoder(w, h, d.fpsNum, d.fpsDen, gop_);
    enc_->put(nullptr, 0, 0, true); enc_->take(); auto s = enc_->sets[0], q = enc_->sets[1]; // VideoToolbox tells its parameter sets with a picture only. This one is thrown away: the next starts anew, with a key frame
    if (s.empty() || q.empty()) no("VideoToolbox returned no parameter sets");
    host_ = g_.buffer(VkDeviceSize(codedW) * codedH * 3 / 2, "video picture readback", Mem::Readback); begin(d, test, std::move(s), std::move(q));
}
void Video::release() {
    delete enc_; enc_ = nullptr; if (g_.checkLost()) return; // as everywhere: the device is given up as a whole
    g_.destroy(nv12); g_.destroy(host_); g_.destroy(table); g_.destroy(small); g_.destroy(smallHost);
}
void Video::copy(VkCommandBuffer c) {
    const VkBufferCopy r{0, 0, VkDeviceSize(codedW) * codedH * 3 / 2}; vkCmdCopyBuffer(c, nv12.buf, host_.buf, 1, &r);
    VkMemoryBarrier2 m{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT}; VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; d.memoryBarrierCount = 1; d.pMemoryBarriers = &m; vkCmdPipelineBarrier2(c, &d);
}
void Video::encode() { enc_->put(static_cast<const uint8_t*>(g_.mappedRead(host_, 0, size_t(codedW) * codedH * 3 / 2)), codedW, codedH, count_ % gop_ == 0); pending_ = true; count_++; }
void Video::collect() {
    if (!pending_) return;
    pending_ = false; enc_->take(); if (file_) file_->frame(enc_->bits.data(), enc_->bits.size(), enc_->key);
}
} // namespace tb
#endif
