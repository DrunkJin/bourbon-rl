// Stands in for the NVIDIA driver and NVRTC where there is no such chip: compiles kernels with the
// host's C++ compiler and runs them on the CPU. So the tests cover the translation to CUDA C++ and
// the order of driver calls, but not the real driver or chip.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <atomic>

static const char* PRELUDE = R"(
#include <math.h>
#define __device__
#define __forceinline__ inline
#define __global__
struct Dim { unsigned x, y, z; };
static thread_local Dim threadIdx, blockIdx, blockDim;
)";

struct Program { std::string source, code, log; };
typedef void (*Kernel)(void*, const unsigned*, const unsigned*, unsigned);
static int depth = 0; // of the context stack

static std::string slurp(const std::string& path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}
static int need(bool ok) { return ok && depth > 0 ? 0 : 201; } // CUDA_ERROR_INVALID_CONTEXT

extern "C" {
int cuInit(unsigned) { return 0; }
int cuGetErrorString(int, const char** s) { *s = "fake error"; return 0; }
int cuDeviceGetCount(int* n) { *n = 1; return 0; }
int cuDeviceGet(int* d, int) { *d = 0; return 0; }
int cuDeviceGetName(char* s, int n, int) { snprintf(s, n, "Imitation"); return 0; }
int cuDeviceGetAttribute(int* v, int which, int) { *v = which == 75 ? 8 : 9; return 0; }
int cuDevicePrimaryCtxRetain(void** c, int) { *c = &depth; return 0; }
int cuCtxPushCurrent_v2(void* c) { depth++; return c == &depth ? 0 : 201; }
int cuCtxPopCurrent_v2(void** c) { *c = &depth; depth--; return 0; }
int cuMemAlloc_v2(uint64_t* p, size_t n) { *p = (uint64_t)aligned_alloc(256, (n + 255) / 256 * 256); return need(*p); }
int cuMemFree_v2(uint64_t p) { free((void*)p); return need(true); }
int cuMemsetD8_v2(uint64_t p, unsigned char v, size_t n) { memset((void*)p, v, n); return need(true); }
int cuMemcpyHtoD_v2(uint64_t p, const void* from, size_t n) { memcpy((void*)p, from, n); return need(true); }
int cuMemcpyDtoH_v2(void* to, uint64_t p, size_t n) { memcpy(to, (void*)p, n); return need(true); }
int cuModuleLoadData(void** m, const void* path) { *m = dlopen((const char*)path, RTLD_NOW); return need(*m); }
int cuModuleUnload(void* m) { dlclose(m); return need(true); }
int cuModuleGetFunction(void** f, void* m, const char* name) {
    *f = dlsym(m, (std::string("run_") + name).c_str());
    return need(*f);
}
int cuLaunchKernel(void* f, unsigned x, unsigned y, unsigned z, unsigned a, unsigned b, unsigned c, unsigned,
                   void*, void** args, void**) {
    unsigned grid[3] = {x, y, z}, block[3] = {a, b, c};
    unsigned n = std::max(1u, std::thread::hardware_concurrency());
    std::atomic<unsigned> next{0};
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < n; t++)
        threads.emplace_back([&] { for (unsigned i; (i = next++) < x * y * z;) ((Kernel)f)(args[0], grid, block, i); });
    for (auto& t : threads) t.join();
    return need(true);
}

const char* nvrtcGetErrorString(int) { return "NVRTC_ERROR_COMPILATION"; }
int nvrtcCreateProgram(void** p, const char* source, const char*, int, const char* const*, const char* const*) {
    *p = new Program{source, "", ""};
    return 0;
}
int nvrtcCompileProgram(void* h, int n, const char* const* options) {
    Program& p = *(Program*)h;
    for (int i = 0; i < n; i++) // Like a compiler that is older than the chip.
        if (strstr(options[i], "compute_89")) { p.log = "unknown architecture"; return 5; }
    static int count = 0;
    std::string base = std::string(getenv("FAKE_CUDA_DIR")) + "/k" + std::to_string(count++);
    std::string source = PRELUDE + p.source;
    std::regex kernel("__global__ void (\\w+)\\((\\w+) a\\)");
    for (std::sregex_iterator i(p.source.begin(), p.source.end(), kernel), end; i != end; ++i)
        source += "extern \"C\" void run_" + (*i)[1].str() + "(void* a, const unsigned* g, const unsigned* b, unsigned i) {\n"
            "blockDim = {b[0], b[1], b[2]}; blockIdx = {i % g[0], i / g[0] % g[1], i / g[0] / g[1]};\n"
            "for (threadIdx.z = 0; threadIdx.z < b[2]; threadIdx.z++) for (threadIdx.y = 0; threadIdx.y < b[1]; threadIdx.y++)\n"
            "for (threadIdx.x = 0; threadIdx.x < b[0]; threadIdx.x++) " + (*i)[1].str() + "(*(" + (*i)[2].str() + "*)a);\n}\n";
    std::ofstream(base + ".cpp") << source;
    std::string command = "c++ -std=c++17 -O1 -w -shared -fPIC -o " + base + ".so " + base + ".cpp 2> " + base + ".log";
    int bad = system(command.c_str());
    p.log = slurp(base + ".log");
    p.code = base + ".so";
    return bad ? 6 : 0;
}
int nvrtcGetPTXSize(void* h, size_t* n) { *n = ((Program*)h)->code.size() + 1; return 0; }
int nvrtcGetPTX(void* h, char* to) { strcpy(to, ((Program*)h)->code.c_str()); return 0; }
int nvrtcGetProgramLogSize(void* h, size_t* n) { *n = ((Program*)h)->log.size() + 1; return 0; }
int nvrtcGetProgramLog(void* h, char* to) { strcpy(to, ((Program*)h)->log.c_str()); return 0; }
int nvrtcDestroyProgram(void** h) { delete (Program*)*h; *h = nullptr; return 0; }
}
