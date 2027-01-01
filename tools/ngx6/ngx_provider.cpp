// Windows x64 Vulkan client for NVIDIA DLSS Super Resolution and Ray Reconstruction.
// This software contains source code provided by NVIDIA Corporation.
// Requires the NVIDIA RTX SDKs license for the NGX SDK and its runtime.
// All Vk objects belong to the caller, which must finish submitting and
// waiting for the recorded work before calling tbNgxClose or unloading us.
#include <windows.h>
#include "project_id.h"
#include <vulkan/vulkan.h>
#include "nvsdk_ngx_helpers_vk.h"
#include "nvsdk_ngx_helpers_dlssd_vk.h"
#include <cstdio>
#include <cstdint>
#include <new>
#include <cwchar>
#include <cmath>
#define EXPORT extern "C" __declspec(dllexport)
namespace {
constexpr char project[] = TB_NGX_PROJECT_ID;
constexpr char engineVersion[] = "0.1.1";
constexpr auto invalid = NVSDK_NGX_Result_FAIL_InvalidParameter;
constexpr auto unsupported = NVSDK_NGX_Result_FAIL_FeatureNotSupported;
static SRWLOCK lock = SRWLOCK_INIT;
struct Guard {
    Guard(){ AcquireSRWLockExclusive(&lock); }
    ~Guard(){ ReleaseSRWLockExclusive(&lock); }
};
uint32_t status(const char* operation, NVSDK_NGX_Result r) {
    if (r == NVSDK_NGX_Result_Success) return 0;
    std::fprintf(stderr, "[DLSS] %s failed 0x%08X\n", operation, (unsigned)r);
    return r ? uint32_t(r) : uint32_t(NVSDK_NGX_Result_Fail);
}
// NGX expects its data directory to be writable. Only resolve the release
// runtime adjacent to this provider, never relative to the current directory.
wchar_t dir[32768]{}, data[32768]{};
const wchar_t* searchPath = dir;
NVSDK_NGX_FeatureCommonInfo common{};
bool paths() {
    if (common.PathListInfo.Length) return true;
    HMODULE mod = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR)&dir[0], &mod)) return false;
    DWORD n = GetModuleFileNameW(mod,dir,_countof(dir));
    if (!n || n >= _countof(dir)) return false;
    wchar_t* end = std::wcsrchr(dir,L'\\');
    if (!end || end-dir+18 >= _countof(dir)) return false;
    *end = L'\0';
    n = GetEnvironmentVariableW(L"LOCALAPPDATA",data,_countof(data));
    if (!n || n+20 >= _countof(data)) return false;
    wcscat_s(data,L"\\Tambora_NGX");
    if (!CreateDirectoryW(data,nullptr) && GetLastError()!=ERROR_ALREADY_EXISTS) return false;
    const DWORD a = GetFileAttributesW(data);
    if (a==INVALID_FILE_ATTRIBUTES || !(a&FILE_ATTRIBUTE_DIRECTORY)) return false;
    common.PathListInfo = {&searchPath,1};
    return true;
}
bool runtimePresent(bool rr) {
    // Keep NGX's shared search path immutable while another session is active.
    wchar_t runtime[_countof(dir)];
    wcscpy_s(runtime,dir);
    wcscat_s(runtime,rr ? L"\\nvngx_dlssd.dll" : L"\\nvngx_dlss.dll");
    const DWORD attr=GetFileAttributesW(runtime);
    return attr!=INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}
struct Session {
    VkDevice device{};
    NVSDK_NGX_Parameter* params{};
    NVSDK_NGX_Handle* feature{};
    NVSDK_NGX_DLSS_Create_Params create{};
    bool rr = false;
    bool first = true;
    Session* next{};
};
Session* sessions = nullptr;
Session** lookup(void* token) {
    Session** pos=&sessions;
    while (*pos && *pos!=token) pos=&(*pos)->next;
    return pos;
}
bool inUse(VkDevice device) {
    for (Session* s=sessions; s; s=s->next) if (s->device==device) return true;
    return false;
}
void dispose(Session* s) {
    if(s->feature) status("ReleaseFeature",NVSDK_NGX_VULKAN_ReleaseFeature(s->feature));
    if(s->params) status("DestroyParameters",NVSDK_NGX_VULKAN_DestroyParameters(s->params));
    if(!inUse(s->device)) status("Shutdown1",NVSDK_NGX_VULKAN_Shutdown1(s->device));
    delete s;
}
}
EXPORT uint32_t __cdecl tbNgxOpen(void** out, VkInstance instance, VkPhysicalDevice pd,
                                   VkDevice device, PFN_vkGetInstanceProcAddr gi, PFN_vkGetDeviceProcAddr gd,
                                   uint32_t w,uint32_t h,uint32_t W,uint32_t H,uint32_t mode) {
    if(!out) return status("Open",invalid);
    *out=nullptr;
    if (!instance || !pd || !device || !gi || !gd || !w || !h || W<32 || H<32 || w>W || h>H ||
        mode<3 || mode>10 || ((mode==6 || mode==10) && (w!=W || h!=H))) return status("Open inputs",invalid);
    Guard guard;
    const bool rr=mode>=7;
    if (!paths()) return status("runtime path / LOCALAPPDATA",NVSDK_NGX_Result_FAIL_UnableToWriteToAppDataPath);
    if (!runtimePresent(rr)) return status(rr ? "nvngx_dlssd.dll" : "nvngx_dlss.dll",unsupported);
    auto* s = new(std::nothrow) Session;
    if (!s) return status("Session allocation",NVSDK_NGX_Result_Fail);
    s->device=device;
    s->rr=rr;
    if (!inUse(device)) {
        auto r=NVSDK_NGX_VULKAN_Init_with_ProjectID(project,NVSDK_NGX_ENGINE_TYPE_CUSTOM,
            engineVersion,data,instance,pd,device,gi,gd,&common,NVSDK_NGX_Version_API);
        if (r!=NVSDK_NGX_Result_Success) { delete s; return status("Init_with_ProjectID",r); }
    }
    auto r=NVSDK_NGX_VULKAN_GetCapabilityParameters(&s->params);
    if (r!=NVSDK_NGX_Result_Success || !s->params) {
        dispose(s);
        return status("GetCapabilityParameters",r==NVSDK_NGX_Result_Success ? unsupported : r);
    }
    int avail=0;
    const char* capability=rr ? NVSDK_NGX_Parameter_SuperSamplingDenoising_Available
                              : NVSDK_NGX_Parameter_SuperSampling_Available;
    r=NVSDK_NGX_Parameter_GetI(s->params,capability,&avail);
    if (r!=NVSDK_NGX_Result_Success || !avail) {
        dispose(s);
        return status(capability,r==NVSDK_NGX_Result_Success ? unsupported : r);
    }
    constexpr NVSDK_NGX_PerfQuality_Value quality[]={
        NVSDK_NGX_PerfQuality_Value_MaxQuality,NVSDK_NGX_PerfQuality_Value_Balanced,
        NVSDK_NGX_PerfQuality_Value_MaxPerf,NVSDK_NGX_PerfQuality_Value_DLAA
    };
    s->create.Feature={w,h,W,H,quality[mode-(rr ? 7 : 3)]};
    s->create.InFeatureCreateFlags=NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
        NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_DepthInverted |
        NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
    s->next=sessions; sessions=s; *out=s;
    return 0;
}
EXPORT uint32_t __cdecl tbNgxCreate(void* token,VkCommandBuffer cmd) {
    Guard guard;
    Session* s=*lookup(token);
    if(!s || !cmd) return status("Create inputs",invalid);
    if(s->feature) return status("Create",NVSDK_NGX_Result_FAIL_FeatureAlreadyExists);
    NVSDK_NGX_Handle* feature=nullptr;
    NVSDK_NGX_Result r;
    if(s->rr) {
        const auto& f=s->create.Feature;
        NVSDK_NGX_DLSSD_Create_Params params{};
        params.InDenoiseMode=NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
        params.InRoughnessMode=NVSDK_NGX_DLSS_Roughness_Mode_Packed;
        params.InUseHWDepth=NVSDK_NGX_DLSS_Depth_Type_HW;
        params.InWidth=f.InWidth; params.InHeight=f.InHeight;
        params.InTargetWidth=f.InTargetWidth; params.InTargetHeight=f.InTargetHeight;
        params.InPerfQualityValue=f.InPerfQualityValue;
        params.InFeatureCreateFlags=s->create.InFeatureCreateFlags;
        r=NGX_VULKAN_CREATE_DLSSD_EXT1(s->device,cmd,1,1,&feature,s->params,&params);
    } else {
        r=NGX_VULKAN_CREATE_DLSS_EXT1(s->device,cmd,1,1,&feature,s->params,&s->create);
    }
    if(r!=NVSDK_NGX_Result_Success) return status("CreateFeature1",r);
    if(!feature) return status("CreateFeature1",NVSDK_NGX_Result_FAIL_UnableToInitializeFeature);
    s->feature=feature;
    return 0;
}
static uint32_t evaluate(void* token, VkCommandBuffer cmd, const VkImage* images,
                         const VkImageView* views, float jitterX, float jitterY, uint32_t reset,
                         bool rr, const float* worldToView, const float* viewToClip) {
    Guard guard;
    Session* s=*lookup(token);
    if(!s || s->rr!=rr || !cmd || !s->feature || !images || !views || !std::isfinite(jitterX) || !std::isfinite(jitterY))
        return status("Eval inputs",invalid);
    const auto& f=s->create.Feature;
    constexpr VkImageSubresourceRange sub{VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    constexpr auto half4=VK_FORMAT_R16G16B16A16_SFLOAT;
    constexpr VkFormat formats[]={half4,VK_FORMAT_R32_SFLOAT,VK_FORMAT_R16G16_SFLOAT,half4,
                                  half4,half4,half4,VK_FORMAT_R16_SFLOAT};
    NVSDK_NGX_Resource_VK res[8]{};
    for (int i=0;i<(rr ? 8 : 4);i++) {
        if(!images[i] || !views[i]) return status("Eval image",invalid);
        const bool output=i==3;
        res[i]=NVSDK_NGX_Create_ImageView_Resource_VK(views[i],images[i],sub,formats[i],
            output ? f.InTargetWidth : f.InWidth, output ? f.InTargetHeight : f.InHeight, output);
    }
    const auto commonArgs=[&](auto& args) {
        args.pInDepth=&res[1]; args.pInMotionVectors=&res[2];
        args.InJitterOffsetX=jitterX; args.InJitterOffsetY=jitterY;
        args.InMVScaleX=float(f.InWidth); args.InMVScaleY=float(f.InHeight);
        args.InRenderSubrectDimensions={f.InWidth,f.InHeight};
        args.InPreExposure=1.f; args.InExposureScale=1.f;
        args.InReset=s->first || reset!=0;
    };
    NVSDK_NGX_Result r;
    if(rr) {
        // Row-major matrices for row vectors. The DLSSD API takes mutable pointers.
        if(!worldToView || !viewToClip) return status("RR matrix missing",invalid);
        float view[16],projection[16];
        for(int i=0;i<16;++i) {
            if(!std::isfinite(worldToView[i]) || !std::isfinite(viewToClip[i]))
                return status("RR matrix non-finite",invalid);
            view[i]=worldToView[i]; projection[i]=viewToClip[i];
        }
        NVSDK_NGX_VK_DLSSD_Eval_Params args{};
        commonArgs(args);
        args.pInColor=&res[0]; args.pInOutput=&res[3];
        args.pInDiffuseAlbedo=&res[4]; args.pInSpecularAlbedo=&res[5];
        args.pInNormals=&res[6]; // Includes linear roughness in W.
        args.pInSpecularHitDistance=&res[7];
        args.pInWorldToViewMatrix=view; args.pInViewToClipMatrix=projection;
        r=NGX_VULKAN_EVALUATE_DLSSD_EXT(cmd,s->feature,s->params,&args);
    } else {
        NVSDK_NGX_VK_DLSS_Eval_Params args{};
        commonArgs(args);
        args.Feature.pInColor=&res[0]; args.Feature.pInOutput=&res[3];
        r=NGX_VULKAN_EVALUATE_DLSS_EXT(cmd,s->feature,s->params,&args);
    }
    if (r==NVSDK_NGX_Result_Success) s->first=false;
    return status(rr ? "EvaluateFeature RR" : "EvaluateFeature SR",r);
}
EXPORT uint32_t __cdecl tbNgxEval(void* token, VkCommandBuffer cmd, const VkImage* images,
                                  const VkImageView* views, float jitterX, float jitterY, uint32_t reset) {
    return evaluate(token,cmd,images,views,jitterX,jitterY,reset,false,nullptr,nullptr);
}
EXPORT uint32_t __cdecl tbNgxEvalRR(void* token, VkCommandBuffer cmd, const VkImage* images,
                                    const VkImageView* views, float jitterX, float jitterY, uint32_t reset,
                                    const float* worldToView,const float* viewToClip) {
    return evaluate(token,cmd,images,views,jitterX,jitterY,reset,true,worldToView,viewToClip);
}
EXPORT void __cdecl tbNgxClose(void* token) {
    Guard guard;
    Session** p=lookup(token);
    if(Session* s=*p){ *p=s->next; dispose(s); }
}
