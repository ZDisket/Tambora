#include "render/video.h"
#include <algorithm>
#include <cmath>
#ifndef __APPLE__ // there: video_apple.cpp
#include <vk_video/vulkan_video_codec_h264std.h>
#include <vk_video/vulkan_video_codec_h264std_encode.h>
namespace tb {
namespace {
constexpr VkFormat kNv12 = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM; constexpr auto kEncode = VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR;
constexpr VkAccessFlags2 kRead = VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR, kWrite = VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR;
struct Profile { // H.264 High, 8 bit 4:2:0; the structures point at each other
    VkVideoEncodeH264ProfileInfoKHR h264{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR}; VkVideoProfileInfoKHR info{VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR, &h264}; VkVideoProfileListInfoKHR list{VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR, nullptr, 1, &info};
    Profile() { h264.stdProfileIdc = STD_VIDEO_H264_PROFILE_IDC_HIGH; info.videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR; info.chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR; info.lumaBitDepth = info.chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR; }
    Profile(const Profile&) = delete;
};
[[noreturn]] void no(const std::string& why) { throw Error(Err::NoDevice, "no video encoding on this graphics card: " + why); }
StdVideoH264LevelIdc level(uint32_t blocks, double perSecond) { // table A-1 of the standard
    struct { StdVideoH264LevelIdc id; uint32_t size; double rate; } t[] = {{STD_VIDEO_H264_LEVEL_IDC_3_1, 3600, 108000}, {STD_VIDEO_H264_LEVEL_IDC_4_0, 8192, 245760}, {STD_VIDEO_H264_LEVEL_IDC_4_2, 8704, 522240}, {STD_VIDEO_H264_LEVEL_IDC_5_1, 36864, 983040}, {STD_VIDEO_H264_LEVEL_IDC_5_2, 36864, 2073600}, {STD_VIDEO_H264_LEVEL_IDC_6_2, 139264, 16711680}};
    for (auto& l : t) if (blocks <= l.size && perSecond <= l.rate) return l.id;
    return STD_VIDEO_H264_LEVEL_IDC_6_2;
}
void imageBarrier(VkCommandBuffer c, VkImage im, uint32_t layers, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 s0, VkAccessFlags2 a0, VkPipelineStageFlags2 s1, VkAccessFlags2 a1) {
    VkImageMemoryBarrier2 m{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2}; m.srcStageMask = s0; m.srcAccessMask = a0; m.dstStageMask = s1; m.dstAccessMask = a1; m.oldLayout = from; m.newLayout = to;
    m.srcQueueFamilyIndex = m.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; m.image = im; m.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; d.imageMemoryBarrierCount = 1; d.pImageMemoryBarriers = &m; vkCmdPipelineBarrier2(c, &d);
}
} // namespace
#else
namespace tb {
#endif

Video::Video(Gpu& g, const tbVideoDesc& d, bool test) : g_(g), test_(test) {
    if (!d.width || !d.height || (d.width | d.height) & 1 || !d.fpsNum || !d.fpsDen) throw Error(Err::BadArgument, "a video needs an even size and a frame rate");
    if (!test && (!d.path || !*d.path || !d.table || d.tableSize < 2 || d.tableSize > 129 || !d.smallWidth || !d.smallHeight || d.smallWidth > d.width || d.smallHeight > d.height)) throw Error(Err::BadArgument, "a video needs a path, a table of colours and the size of the small picture");
    w = d.width; h = d.height; codedW = (w + 15) & ~15u; codedH = (h + 15) & ~15u; smallW = d.smallWidth; smallH = d.smallHeight;
#ifndef __APPLE__
    if (g.vfam == UINT32_MAX) no("the driver does not offer H.264 encoding through Vulkan");
#endif
    try { make(d, test); } catch (...) { release(); throw; }
}
Video::~Video() { try { finish(); } catch (const std::exception& e) { logf("video: %s", e.what()); } release(); }

void Video::begin(const tbVideoDesc& d, bool test, std::vector<uint8_t> s, std::vector<uint8_t> q) {
    nv12 = g_.buffer(VkDeviceSize(codedW) * codedH * 3 / 2, "video picture");
    if (test) {
        for (int i = 0; i < 2; i++) { collect(); g_.submit([&](VkCommandBuffer c) { vkCmdFillBuffer(c, nv12.buf, 0, VK_WHOLE_SIZE, 0x80808080u); Gpu::barrierAll(c); copy(c); }); encode(); }
        collect(); return;
    }
    tableSize = d.tableSize; std::vector<uint16_t> t(size_t(tableSize) * tableSize * tableSize * 4); for (size_t i = 0; i < t.size(); i++) t[i] = i % 4 == 3 ? 0 : uint16_t(std::clamp(d.table[i / 4 * 3 + i % 4], 0.f, 1.f) * 65535.f + .5f);
    table = g_.uploadBytes(t.data(), t.size() * 2, "video colours"); const VkDeviceSize sb = VkDeviceSize(smallW) * smallH * 8; small = g_.buffer(sb, "small picture"); smallHost = g_.buffer(sb, "small picture readback", Mem::Readback);
    file_ = std::make_unique<Mp4>(d.path, w, h, d.fpsNum, d.fpsDen, std::move(s), std::move(q), d.sound ? d.sound : "");
}

#ifndef __APPLE__
VkImage Video::image(VkImageUsageFlags usage, uint32_t layers, VkDeviceMemory* mem, VkImageView* views) {
    Profile p; const uint32_t fam[2] = {g_.qfam, g_.vfam}; const bool both = usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT; // filled on the main queue: not every encode queue can copy
    VkImageCreateInfo i{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &p.list}; i.imageType = VK_IMAGE_TYPE_2D; i.format = kNv12; i.extent = {codedW, codedH, 1}; i.mipLevels = 1; i.arrayLayers = layers; i.samples = VK_SAMPLE_COUNT_1_BIT; i.usage = usage;
    if (both) { i.sharingMode = VK_SHARING_MODE_CONCURRENT; i.queueFamilyIndexCount = 2; i.pQueueFamilyIndices = fam; }
    VkImage im; VKC(vkCreateImage(g_.dev, &i, nullptr, &im)); (both ? src_ : dpb_) = im; VkMemoryRequirements r; vkGetImageMemoryRequirements(g_.dev, im, &r);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(g_.phys, &mp); uint32_t t = 0; while (t < mp.memoryTypeCount && !((r.memoryTypeBits >> t & 1) && (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) t++;
    if (t == mp.memoryTypeCount) no("no memory for its pictures");
    VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; a.allocationSize = r.size; a.memoryTypeIndex = t; VKC(vkAllocateMemory(g_.dev, &a, nullptr, mem)); mem_.push_back(*mem); VKC(vkBindImageMemory(g_.dev, im, *mem, 0));
    for (uint32_t k = 0; k < layers; k++) { VkImageViewUsageCreateInfo u{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr, usage & ~VkImageUsageFlags(VK_IMAGE_USAGE_TRANSFER_DST_BIT)}; VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, &u}; v.image = im; v.viewType = VK_IMAGE_VIEW_TYPE_2D; v.format = kNv12; v.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, k, 1}; VKC(vkCreateImageView(g_.dev, &v, nullptr, views + k)); }
    return im;
}

void Video::make(const tbVideoDesc& d, bool test) {
    Profile p; const VkDevice dev = g_.dev;
    VkVideoEncodeH264CapabilitiesKHR hc{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_CAPABILITIES_KHR}; VkVideoEncodeCapabilitiesKHR ec{VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR, &hc}; VkVideoCapabilitiesKHR cap{VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR, &ec};
    if (vkGetPhysicalDeviceVideoCapabilitiesKHR(g_.phys, &p.info, &cap) < 0) no("H.264 High with 8 bit is missing");
    const auto &lo = cap.minCodedExtent, &hi = cap.maxCodedExtent; if (codedW < lo.width || codedH < lo.height || codedW > hi.width || codedH > hi.height) no("it takes pictures from " + std::to_string(lo.width) + " x " + std::to_string(lo.height) + " to " + std::to_string(hi.width) + " x " + std::to_string(hi.height));
    if (cap.maxDpbSlots < 2 || cap.maxActiveReferencePictures < 1 || hc.maxPPictureL0ReferenceCount < 1) no("it cannot build on the picture before");
    if (!(ec.rateControlModes & VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR)) no("it has no constant quality");
    for (VkImageUsageFlags u : {VkImageUsageFlags(VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_DST_BIT), VkImageUsageFlags(VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR)}) {
        VkPhysicalDeviceVideoFormatInfoKHR fi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR, &p.list, u}; uint32_t n = 0; vkGetPhysicalDeviceVideoFormatPropertiesKHR(g_.phys, &fi, &n, nullptr); std::vector<VkVideoFormatPropertiesKHR> f(n, {VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR}); if (n) vkGetPhysicalDeviceVideoFormatPropertiesKHR(g_.phys, &fi, &n, f.data());
        if (std::none_of(f.begin(), f.end(), [](auto& x) { return x.format == kNv12 && x.imageTiling == VK_IMAGE_TILING_OPTIMAL; })) no("it does not take NV12 pictures");
    }
    // 24: as many bits as "high quality" with Blender's encoder (about 30 Mbit/s for a noisy film in 1080p at 60 pictures a second), and a little closer to the original
    qp_ = std::clamp(24, hc.minQp, hc.maxQp); const double fps = double(d.fpsNum) / d.fpsDen; gop_ = (uint32_t)std::clamp(std::lround(fps), 10l, 120l);

    VkVideoSessionCreateInfoKHR sc{VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR}; sc.queueFamilyIndex = g_.vfam; sc.pVideoProfile = &p.info; sc.pictureFormat = sc.referencePictureFormat = kNv12; sc.maxCodedExtent = {codedW, codedH}; sc.maxDpbSlots = 2; sc.maxActiveReferencePictures = 1; sc.pStdHeaderVersion = &cap.stdHeaderVersion;
    VKC(vkCreateVideoSessionKHR(dev, &sc, nullptr, &session_));
    uint32_t n = 0; VKC(vkGetVideoSessionMemoryRequirementsKHR(dev, session_, &n, nullptr)); std::vector<VkVideoSessionMemoryRequirementsKHR> mr(n, {VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR}); VKC(vkGetVideoSessionMemoryRequirementsKHR(dev, session_, &n, mr.data())); std::vector<VkBindVideoSessionMemoryInfoKHR> bind;
    for (uint32_t i = 0; i < n; i++) {
        const auto& r = mr[i].memoryRequirements; uint32_t t = 0; while (t < 31 && !(r.memoryTypeBits >> t & 1)) t++;
        VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; a.allocationSize = r.size; a.memoryTypeIndex = t; VkDeviceMemory m; VKC(vkAllocateMemory(dev, &a, nullptr, &m)); mem_.push_back(m);
        VkBindVideoSessionMemoryInfoKHR b{VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR}; b.memoryBindIndex = mr[i].memoryBindIndex; b.memory = m; b.memorySize = r.size; bind.push_back(b);
    }
    if (n) VKC(vkBindVideoSessionMemoryKHR(dev, session_, n, bind.data()));

    StdVideoH264SequenceParameterSetVui vui{}; vui.flags.video_signal_type_present_flag = vui.flags.color_description_present_flag = vui.flags.timing_info_present_flag = vui.flags.fixed_frame_rate_flag = vui.flags.bitstream_restriction_flag = 1; vui.video_format = 5; // unspecified
    vui.colour_primaries = vui.transfer_characteristics = vui.matrix_coefficients = 1; vui.num_units_in_tick = d.fpsDen; vui.time_scale = 2 * d.fpsNum; vui.max_dec_frame_buffering = 1;
    StdVideoH264SequenceParameterSet sps{}; sps.flags.direct_8x8_inference_flag = sps.flags.frame_mbs_only_flag = sps.flags.vui_parameters_present_flag = 1; sps.flags.frame_cropping_flag = codedW != w || codedH != h; sps.profile_idc = STD_VIDEO_H264_PROFILE_IDC_HIGH; sps.level_idc = std::min(level(codedW / 16 * (codedH / 16), fps * (codedW / 16) * (codedH / 16)), hc.maxLevelIdc);
    sps.chroma_format_idc = STD_VIDEO_H264_CHROMA_FORMAT_IDC_420; sps.log2_max_frame_num_minus4 = 4; sps.pic_order_cnt_type = STD_VIDEO_H264_POC_TYPE_0; sps.log2_max_pic_order_cnt_lsb_minus4 = 4; sps.max_num_ref_frames = 1; sps.pic_width_in_mbs_minus1 = codedW / 16 - 1; sps.pic_height_in_map_units_minus1 = codedH / 16 - 1; sps.frame_crop_right_offset = (codedW - w) / 2; sps.frame_crop_bottom_offset = (codedH - h) / 2; sps.pSequenceParameterSetVui = &vui;
    StdVideoH264PictureParameterSet pps{}; pps.flags.transform_8x8_mode_flag = !!(hc.stdSyntaxFlags & VK_VIDEO_ENCODE_H264_STD_TRANSFORM_8X8_MODE_FLAG_SET_BIT_KHR); pps.flags.entropy_coding_mode_flag = !!(hc.stdSyntaxFlags & VK_VIDEO_ENCODE_H264_STD_ENTROPY_CODING_MODE_FLAG_SET_BIT_KHR); pps.flags.deblocking_filter_control_present_flag = 1;
    VkVideoEncodeH264SessionParametersAddInfoKHR add{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR}; add.stdSPSCount = add.stdPPSCount = 1; add.pStdSPSs = &sps; add.pStdPPSs = &pps;
    VkVideoEncodeH264SessionParametersCreateInfoKHR hp{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR}; hp.maxStdSPSCount = hp.maxStdPPSCount = 1; hp.pParametersAddInfo = &add; VkVideoSessionParametersCreateInfoKHR pc{VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR, &hp}; pc.videoSession = session_; VKC(vkCreateVideoSessionParametersKHR(dev, &pc, nullptr, &params_));
    // The driver may have changed what it was given: the file gets the sets as it writes them
    VkVideoEncodeH264SessionParametersGetInfoKHR hg{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_GET_INFO_KHR}; hg.writeStdSPS = hg.writeStdPPS = 1; VkVideoEncodeSessionParametersGetInfoKHR get{VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_GET_INFO_KHR, &hg}; get.videoSessionParameters = params_;
    size_t size = 0; VKC(vkGetEncodedVideoSessionParametersKHR(dev, &get, nullptr, &size, nullptr)); std::vector<uint8_t> head(size), s, q; VKC(vkGetEncodedVideoSessionParametersKHR(dev, &get, nullptr, &size, head.data()));
    for (auto [a, k] : nalUnits(head.data(), size)) { if ((a[0] & 31) == 7) s.assign(a, a + k); if ((a[0] & 31) == 8) q.assign(a, a + k); }
    if (s.empty() || q.empty()) no("the driver returned no parameter sets");

    VkDeviceMemory m; image(VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1, &m, &srcView_); image(VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR, 2, &m, dpbView_);
    { // room for a picture that does not compress at all
        const VkDeviceSize al = std::max<VkDeviceSize>(cap.minBitstreamBufferSizeAlignment, 1); bitsSize_ = (std::max<VkDeviceSize>(VkDeviceSize(codedW) * codedH * 2, 1u << 20) + al - 1) / al * al;
        VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &p.list}; b.size = bitsSize_; b.usage = VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR; VKC(vkCreateBuffer(dev, &b, nullptr, &bits_)); VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev, bits_, &r);
        VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(g_.phys, &mp); int t = -1;
        for (VkMemoryPropertyFlags want : {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT), VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)}) for (uint32_t i = 0; i < mp.memoryTypeCount && t < 0; i++) if ((r.memoryTypeBits >> i & 1) && (mp.memoryTypes[i].propertyFlags & want) == want) t = (int)i;
        if (t < 0) no("its output cannot be read"); bitsCoherent_ = mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; a.allocationSize = r.size; a.memoryTypeIndex = (uint32_t)t; VKC(vkAllocateMemory(dev, &a, nullptr, &bitsMem_)); mem_.push_back(bitsMem_); VKC(vkBindBufferMemory(dev, bits_, bitsMem_, 0)); void* at; VKC(vkMapMemory(dev, bitsMem_, 0, VK_WHOLE_SIZE, 0, &at)); bitsAt_ = (const uint8_t*)at;
    }
    VkQueryPoolVideoEncodeFeedbackCreateInfoKHR qf{VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR, &p.info}; qf.encodeFeedbackFlags = VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR | VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR; VkQueryPoolCreateInfo qc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, &qf}; qc.queryType = VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR; qc.queryCount = 1; VKC(vkCreateQueryPool(dev, &qc, nullptr, &query_));
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; cp.queueFamilyIndex = g_.vfam; VKC(vkCreateCommandPool(dev, &cp, nullptr, &pool_)); VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = pool_; ca.commandBufferCount = 1; VKC(vkAllocateCommandBuffers(dev, &ca, &cb_)); VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VKC(vkCreateFence(dev, &fc, nullptr, &fence_));
    begin(d, test, std::move(s), std::move(q));
}

void Video::release() {
    if (g_.checkLost()) return; // as everywhere: the device is given up as a whole
    const VkDevice dev = g_.dev; if (pending_) vkWaitForFences(dev, 1, &fence_, VK_TRUE, 5'000'000'000ull);
    g_.destroy(nv12); g_.destroy(table); g_.destroy(small); g_.destroy(smallHost);
    if (fence_) vkDestroyFence(dev, fence_, nullptr); if (pool_) vkDestroyCommandPool(dev, pool_, nullptr); if (query_) vkDestroyQueryPool(dev, query_, nullptr);
    for (VkImageView v : {srcView_, dpbView_[0], dpbView_[1]}) if (v) vkDestroyImageView(dev, v, nullptr);
    if (src_) vkDestroyImage(dev, src_, nullptr); if (dpb_) vkDestroyImage(dev, dpb_, nullptr); if (bits_) vkDestroyBuffer(dev, bits_, nullptr);
    if (params_) vkDestroyVideoSessionParametersKHR(dev, params_, nullptr); if (session_) vkDestroyVideoSessionKHR(dev, session_, nullptr); for (VkDeviceMemory m : mem_) vkFreeMemory(dev, m, nullptr);
}
void Video::loss(VkResult r, const char* what) { if (r == VK_TIMEOUT) { g_.lost = g_.hung = true; Gpu::losses++; throw Error(Err::DeviceLost, std::string(what) + ": the video encoder did not answer"); } if (r == VK_ERROR_DEVICE_LOST) { g_.lost = true; Gpu::losses++; } vkCheck(r, what); }

void Video::copy(VkCommandBuffer c) {
    imageBarrier(c, src_, 1, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkBufferImageCopy r[2]{}; r[0].imageSubresource = {VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 0, 1}; r[0].imageExtent = {codedW, codedH, 1}; r[1].bufferOffset = VkDeviceSize(codedW) * codedH; r[1].imageSubresource = {VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 0, 1}; r[1].imageExtent = {codedW / 2, codedH / 2, 1};
    vkCmdCopyBufferToImage(c, nv12.buf, src_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 2, r);
    imageBarrier(c, src_, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
}

void Video::encode() {
    const uint32_t in = count_ % gop_, cur = count_ & 1, ref = cur ^ 1; const bool key = !in; frameNum_[cur] = in;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; VKC(vkBeginCommandBuffer(cb_, &bi)); vkCmdResetQueryPool(cb_, query_, 0, 1);
    imageBarrier(cb_, src_, 1, VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR, VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, kEncode, kRead);
    imageBarrier(cb_, dpb_, 2, count_ ? VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR, kEncode, count_ ? kWrite : 0, kEncode, kRead | kWrite);
    VkVideoPictureResourceInfoKHR pr[2]; StdVideoEncodeH264ReferenceInfo ri[2]{}; VkVideoEncodeH264DpbSlotInfoKHR ds[2]; VkVideoReferenceSlotInfoKHR sl[2];
    for (uint32_t s = 0; s < 2; s++) {
        pr[s] = {VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR}; pr[s].codedExtent = {codedW, codedH}; pr[s].imageViewBinding = dpbView_[s]; ri[s].primary_pic_type = frameNum_[s] ? STD_VIDEO_H264_PICTURE_TYPE_P : STD_VIDEO_H264_PICTURE_TYPE_IDR; ri[s].FrameNum = frameNum_[s]; ri[s].PicOrderCnt = int32_t(2 * frameNum_[s]);
        ds[s] = {VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR}; ds[s].pStdReferenceInfo = &ri[s]; sl[s] = {VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR, &ds[s]}; sl[s].slotIndex = (int)s; sl[s].pPictureResource = &pr[s];
    }
    VkVideoReferenceSlotInfoKHR act[2]; uint32_t na = 0; if (!key) act[na++] = sl[ref]; act[na] = sl[cur]; act[na++].slotIndex = -1;
    VkVideoEncodeRateControlInfoKHR rc{VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR}; rc.rateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR;
    VkVideoBeginCodingInfoKHR bc{VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR, count_ ? &rc : nullptr}; bc.videoSession = session_; bc.videoSessionParameters = params_; bc.referenceSlotCount = na; bc.pReferenceSlots = act; vkCmdBeginVideoCodingKHR(cb_, &bc);
    if (!count_) { VkVideoCodingControlInfoKHR cc{VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR, &rc}; cc.flags = VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR | VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR; vkCmdControlVideoCodingKHR(cb_, &cc); }
    StdVideoEncodeH264SliceHeader sh{}; sh.slice_type = key ? STD_VIDEO_H264_SLICE_TYPE_I : STD_VIDEO_H264_SLICE_TYPE_P; VkVideoEncodeH264NaluSliceInfoKHR ns{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_NALU_SLICE_INFO_KHR}; ns.constantQp = qp_; ns.pStdSliceHeader = &sh;
    StdVideoEncodeH264ReferenceListsInfo rl{}; std::fill_n(rl.RefPicList0, STD_VIDEO_H264_MAX_NUM_LIST_REF, uint8_t(STD_VIDEO_H264_NO_REFERENCE_PICTURE)); std::fill_n(rl.RefPicList1, STD_VIDEO_H264_MAX_NUM_LIST_REF, uint8_t(STD_VIDEO_H264_NO_REFERENCE_PICTURE)); if (!key) rl.RefPicList0[0] = (uint8_t)ref;
    StdVideoEncodeH264PictureInfo pi{}; pi.flags.IdrPicFlag = key; pi.flags.is_reference = 1; pi.idr_pic_id = uint16_t(count_ / gop_ & 1); pi.primary_pic_type = ri[cur].primary_pic_type; pi.frame_num = in; pi.PicOrderCnt = int32_t(2 * in); pi.pRefLists = &rl;
    VkVideoEncodeH264PictureInfoKHR hi{VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PICTURE_INFO_KHR}; hi.naluSliceEntryCount = 1; hi.pNaluSliceEntries = &ns; hi.pStdPictureInfo = &pi;
    VkVideoEncodeInfoKHR ei{VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR, &hi}; ei.dstBuffer = bits_; ei.dstBufferRange = bitsSize_; ei.srcPictureResource = {VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR}; ei.srcPictureResource.codedExtent = {codedW, codedH}; ei.srcPictureResource.imageViewBinding = srcView_; ei.pSetupReferenceSlot = &sl[cur]; if (!key) { ei.referenceSlotCount = 1; ei.pReferenceSlots = &sl[ref]; }
    vkCmdBeginQuery(cb_, query_, 0, 0); vkCmdEncodeVideoKHR(cb_, &ei); vkCmdEndQuery(cb_, query_, 0); VkVideoEndCodingInfoKHR en{VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR}; vkCmdEndVideoCodingKHR(cb_, &en);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, kEncode, kWrite, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT}; VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; di.memoryBarrierCount = 1; di.pMemoryBarriers = &mb; vkCmdPipelineBarrier2(cb_, &di);
    VKC(vkEndCommandBuffer(cb_)); VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb_, 0}; VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2}; si.commandBufferInfoCount = 1; si.pCommandBufferInfos = &ci;
    loss(vkQueueSubmit2(g_.vqueue, 1, &si, fence_), "video encoding"); pending_ = true; pendingKey_ = key; count_++;
}

void Video::collect() {
    if (!pending_) return;
    if (g_.checkLost()) throw Error(Err::DeviceLost, "GPU device was lost earlier");
    loss(vkWaitForFences(g_.dev, 1, &fence_, VK_TRUE, 10'000'000'000ull), "video encoding"); pending_ = false; VKC(vkResetFences(g_.dev, 1, &fence_));
    struct { uint32_t offset, bytes; int32_t status; } r{}; VKC(vkGetQueryPoolResults(g_.dev, query_, 0, 1, sizeof r, &r, sizeof r, VK_QUERY_RESULT_WITH_STATUS_BIT_KHR));
    if (r.status != VK_QUERY_RESULT_STATUS_COMPLETE_KHR || !r.bytes || VkDeviceSize(r.offset) + r.bytes > bitsSize_) throw Error(Err::Generic, "the video encoder failed (status " + std::to_string(r.status) + ")");
    if (!bitsCoherent_) { VkMappedMemoryRange m{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE}; m.memory = bitsMem_; m.size = VK_WHOLE_SIZE; VKC(vkInvalidateMappedMemoryRanges(g_.dev, 1, &m)); }
    if (file_) file_->frame(bitsAt_ + r.offset, r.bytes, pendingKey_);
}
#endif
uint32_t Video::finish() {
    if (!file_) return 0;
    std::string why; Err code = Err::Generic; try { collect(); } catch (const Error& e) { why = e.what(); code = e.code; } // the pictures before it are still a video
    const uint32_t n = file_->frames(); auto f = std::move(file_); f->finish(); if (!why.empty()) throw Error(code, why); return n;
}
} // namespace tb
