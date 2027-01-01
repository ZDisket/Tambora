// Vulkan DLSS feature extension query, for validation on Windows.
#include <windows.h>
#include "project_id.h"
#include <cstdio>
#include <cstdint>
#include <vulkan/vulkan.h>
#include "nvsdk_ngx_helpers_vk.h"
int main(int argc, char** argv){
    auto vk = LoadLibraryExW(L"vulkan-1.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(!vk) return 2;
    auto get = (PFN_vkGetInstanceProcAddr)GetProcAddress(vk,"vkGetInstanceProcAddr");
    wchar_t cache[1024],base[1024];
    GetEnvironmentVariableW(L"LOCALAPPDATA",cache,1024);
    wcscat_s(cache,L"\\Tambora_NGX"); CreateDirectoryW(cache,nullptr);
    GetCurrentDirectoryW(1024,base);
    const wchar_t* dir=base;
    NVSDK_NGX_FeatureCommonInfo com{};
    com.PathListInfo={&dir,1};
    NVSDK_NGX_FeatureDiscoveryInfo info{};
    info.SDKVersion=NVSDK_NGX_Version_API;
    const bool rr=argc==2 && !lstrcmpiA(argv[1],"rr");
    info.FeatureID=rr ? NVSDK_NGX_Feature_RayReconstruction : NVSDK_NGX_Feature_SuperSampling;
    std::puts(rr ? "DLSS Ray Reconstruction" : "DLSS Super Resolution");
    info.Identifier.IdentifierType=NVSDK_NGX_Application_Identifier_Type_Project_Id;
    info.Identifier.v.ProjectDesc={TB_NGX_PROJECT_ID,NVSDK_NGX_ENGINE_TYPE_CUSTOM,"0.1.1"};
    info.FeatureInfo=&com; info.ApplicationDataPath=cache;
    std::uint32_t count=0; VkExtensionProperties *ext=nullptr;
    auto r=NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&info,&count,&ext);
    std::printf("Instance rc %08x count=%u\n",r,count);
    const char* names[64]{}; if (count>64) return 3;
    for(unsigned i=0;i<count;i++){names[i]=ext[i].extensionName; std::puts(names[i]);}
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion=VK_API_VERSION_1_3; app.pApplicationName="NGX extension probe";
    VkInstanceCreateInfo desc{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    desc.pApplicationInfo=&app;desc.enabledExtensionCount=count;desc.ppEnabledExtensionNames=names;
    VkInstance instance{};
    auto make = (PFN_vkCreateInstance)get(nullptr,"vkCreateInstance");
    if(make(&desc,nullptr,&instance)!=VK_SUCCESS) return 4;
    auto list=(PFN_vkEnumeratePhysicalDevices)get(instance,"vkEnumeratePhysicalDevices");
    auto props=(PFN_vkGetPhysicalDeviceProperties)get(instance,"vkGetPhysicalDeviceProperties");
    VkPhysicalDevice pd[8]{};uint32_t n=8;
    list(instance,&n,pd);
    for(unsigned j=0;j<n;j++){
        VkPhysicalDeviceProperties dev{};props(pd[j],&dev);
        if(dev.vendorID!=0x10de)continue;
        ext=nullptr; count=0;
        r=NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(instance,pd[j],&info,&count,&ext);
        std::printf("Device %s rc %08x count=%u\n",dev.deviceName,r,count);
        for(unsigned i=0;i<count && ext;i++)std::puts(ext[i].extensionName);
    }
    ((PFN_vkDestroyInstance)get(instance,"vkDestroyInstance"))(instance,nullptr);
    return 0;
}
