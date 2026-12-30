// The finished pictures of an animation as an H.264 video, encoded by the graphics card (Vulkan Video; VideoToolbox on macOS) while the next picture is under way.
#pragma once
#include "core/gpu.h"
#include "core/mp4.h"
#include "tambora.h"
#include <memory>
namespace tb {
class Video {
public:
    // Throws NoDevice, with the reason, where card or driver cannot do it. test: no file; two grey pictures go through the encoder.
    Video(Gpu& g, const tbVideoDesc& d, bool test);
    ~Video(); // finishes the file
    Video(const Video&) = delete; Video& operator=(const Video&) = delete;
    uint32_t finish(); // -> pictures in the file
    // One picture: collect() the one before, record copy() behind the pass that filled nv12, submit that, then encode().
    void collect(); void copy(VkCommandBuffer c); void encode();
    uint32_t w, h, codedW, codedH, smallW, smallH, tableSize = 0; Buffer nv12, table, small, smallHost;
private:
    void make(const tbVideoDesc& d, bool test); void release();
    void begin(const tbVideoDesc& d, bool test, std::vector<uint8_t> sps, std::vector<uint8_t> pps); // the end of make(), once the encoder is there
#ifdef __APPLE__
    Gpu& g_; std::unique_ptr<Mp4> file_; bool test_; // render/video_apple.cpp
    struct Encoder; Encoder* enc_ = nullptr; Buffer host_; uint32_t gop_ = 60, count_ = 0; bool pending_ = false;
#else
    void loss(VkResult r, const char* what);
    VkImage image(VkImageUsageFlags usage, uint32_t layers, VkDeviceMemory* mem, VkImageView* views);
    Gpu& g_; std::unique_ptr<Mp4> file_; bool test_;
    VkVideoSessionKHR session_ = VK_NULL_HANDLE; VkVideoSessionParametersKHR params_ = VK_NULL_HANDLE; std::vector<VkDeviceMemory> mem_;
    VkImage src_ = VK_NULL_HANDLE, dpb_ = VK_NULL_HANDLE; VkImageView srcView_ = VK_NULL_HANDLE, dpbView_[2] = {};
    VkBuffer bits_ = VK_NULL_HANDLE; const uint8_t* bitsAt_ = nullptr; VkDeviceSize bitsSize_ = 0; bool bitsCoherent_ = true; VkDeviceMemory bitsMem_ = VK_NULL_HANDLE;
    VkQueryPool query_ = VK_NULL_HANDLE; VkCommandPool pool_ = VK_NULL_HANDLE; VkCommandBuffer cb_ = VK_NULL_HANDLE; VkFence fence_ = VK_NULL_HANDLE;
    uint32_t gop_ = 60, count_ = 0, frameNum_[2] = {}; bool pending_ = false, pendingKey_ = false; int qp_ = 24;
#endif
};
} // namespace tb
