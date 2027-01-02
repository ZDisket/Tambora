// MinGW frees the thread_local objects of a thread that ends before it runs their destructors, which then free what is no longer theirs:
// damaged heap, and Windows may end Blender (0xc0000374). Both are clean-ups that winpthreads runs in the order in which they were
// registered, and the memory registers on the first use of any such object. This runs before all of them and puts the destructors first.
#ifdef _WIN32
extern "C" int __cxa_thread_atexit(void (*)(void*), void*, void*);
static void nothing(void*) {}
__attribute__((constructor(101), used)) static void destructorsBeforeMemory() { __cxa_thread_atexit(nothing, nullptr, nullptr); }
#endif
