#include "glitter/display_carveout.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "glitter/dtype.hpp"

#ifdef __linux__
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if GLITTER_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace glitter {

namespace {

std::string trim_ascii(std::string s) {
  auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
  while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
  return s;
}

std::string read_small_file(const std::filesystem::path& p) {
  std::ifstream f(p);
  if (!f) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

#ifdef __linux__

// NVIDIA open-gpu-kernel-modules RM ioctl ABI (stable across 580.76.05 .. 615.x).
constexpr unsigned long kIoctlRmAlloc = 0xc020462bul;
constexpr unsigned long kIoctlRmControl = 0xc020462aul;
constexpr unsigned long kIoctlCheckVersionStr = 0xc04846d2ul;
constexpr unsigned long kIoctlRegisterFd = 0xc00446c9ul;

constexpr std::uint32_t kNv01RootClient = 0x41u;
constexpr std::uint32_t kNv01Device0 = 0x80u;
constexpr std::uint32_t kNv20Subdevice0 = 0x2080u;
constexpr std::uint32_t kNv01MemorySystem = 0x3eu;

constexpr std::uint32_t kCmdFbGetCarveoutRegionInfo = 0x20801360u;
constexpr std::uint32_t kCmdOsUnixExportObjectToFd = 0x3d05u;
constexpr std::uint32_t kExportObjectTypeRm = 1u;
constexpr std::uint32_t kCarveoutDisplayFrm = 0u;

// NVOS32_ATTR_LOCATION_PCI | PHYSICALITY_CONTIGUOUS | COHERENCY_CACHED
constexpr std::uint32_t kScanoutAttr = (1u << 25) | (2u << 27) | (1u << 29);
// NVOS32_ATTR2_USE_SCANOUT_CARVEOUT_TRUE | GPU_CACHEABLE_YES (full L2 speed!)
constexpr std::uint32_t kScanoutAttr2 = (1u << 10) | (1u << 2);
// Non-zero RM owner tag ("GLIT")
constexpr std::uint32_t kRmOwnerTag = 0x54494c47u;
constexpr std::uint32_t kVersionCmdQuery = static_cast<std::uint32_t>('2');
constexpr std::uint32_t kRmStatusNoMemory = 0x51u;

constexpr std::uint32_t kHandleDevice = 0x5c000001u;
constexpr std::uint32_t kHandleSubdevice = 0x5c000002u;
constexpr std::uint32_t kHandleMemory = 0x5c000010u;

struct RmApiVersion {
  std::uint32_t cmd{0};
  std::uint32_t reply{0};
  char version[64]{};
};
static_assert(sizeof(RmApiVersion) == 72);

struct RmAllocParams {
  std::uint32_t h_root{0};
  std::uint32_t h_parent{0};
  std::uint32_t h_new{0};
  std::uint32_t h_class{0};
  std::uint64_t params{0};
  std::uint32_t params_size{0};
  std::uint32_t status{0};
};
static_assert(sizeof(RmAllocParams) == 32);

struct RmControlParams {
  std::uint32_t h_client{0};
  std::uint32_t h_object{0};
  std::uint32_t cmd{0};
  std::uint32_t flags{0};
  std::uint64_t params{0};
  std::uint32_t params_size{0};
  std::uint32_t status{0};
};
static_assert(sizeof(RmControlParams) == 32);

struct RmCarveoutRegion {
  std::uint64_t base{0};
  std::uint64_t size{0};
  std::uint32_t kind{0};
  std::uint32_t pad{0};
};
static_assert(sizeof(RmCarveoutRegion) == 24);

struct RmCarveoutRegionInfo {
  std::uint32_t count{0};
  std::uint32_t pad{0};
  RmCarveoutRegion regions[8]{};
};
static_assert(sizeof(RmCarveoutRegionInfo) == 200);

struct RmMemoryAlloc {
  std::uint32_t owner{0};
  std::uint32_t kind{0};
  std::uint32_t flags{0};
  std::uint32_t surface[3]{};
  std::uint32_t attr{0};
  std::uint32_t attr2{0};
  std::uint32_t format[4]{};
  std::uint64_t range[2]{};
  std::uint64_t size{0};
  std::uint64_t rest[7]{};
};
static_assert(sizeof(RmMemoryAlloc) == 128);

struct RmExportToFd {
  std::uint32_t kind{0};
  std::uint32_t h_device{0};
  std::uint32_t h_parent{0};
  std::uint32_t h_object{0};
  std::int32_t fd{-1};
  std::uint32_t flags{0};
};
static_assert(sizeof(RmExportToFd) == 24);

template <typename T>
struct RmPadded {
  T params{};
  std::uint8_t tail[1024]{};
};

struct ExportedCarveout {
  int fd{-1};
  std::uint64_t size{0};
  std::uint64_t region{0};
  std::string driver;
};

bool open_dev(const char* path, bool cloexec, int& fd_out, std::string* err_out) {
  const int flags = O_RDWR | (cloexec ? O_CLOEXEC : 0);
  const int fd = ::open(path, flags);
  if (fd < 0) {
    if (err_out) *err_out = std::string("open ") + path + ": " + std::strerror(errno);
    return false;
  }
  fd_out = fd;
  return true;
}

template <typename T>
bool rm_ioctl(int fd, unsigned long req, T* arg, const char* what, std::string* err_out) {
  if (::ioctl(fd, req, arg) < 0) {
    if (err_out) *err_out = std::string("ioctl ") + what + ": " + std::strerror(errno);
    return false;
  }
  return true;
}

bool rm_try_alloc(int ctl, std::uint32_t root, std::uint32_t parent, std::uint32_t handle,
                  std::uint32_t cls, void* params, std::uint32_t params_size, const char* what,
                  std::uint32_t& status_out, std::uint32_t& new_handle_out, std::string* err_out) {
  RmAllocParams a{};
  a.h_root = root;
  a.h_parent = parent;
  a.h_new = handle;
  a.h_class = cls;
  a.params = reinterpret_cast<std::uint64_t>(params);
  a.params_size = params_size;
  if (!rm_ioctl(ctl, kIoctlRmAlloc, &a, what, err_out)) return false;
  status_out = a.status;
  new_handle_out = a.h_new;
  return true;
}

bool rm_control(int ctl, std::uint32_t client, std::uint32_t obj, std::uint32_t cmd, void* params,
                std::uint32_t params_size, const char* what, std::string* err_out) {
  RmControlParams c{};
  c.h_client = client;
  c.h_object = obj;
  c.cmd = cmd;
  c.params = reinterpret_cast<std::uint64_t>(params);
  c.params_size = params_size;
  if (!rm_ioctl(ctl, kIoctlRmControl, &c, what, err_out)) return false;
  if (c.status != 0) {
    if (err_out) {
      char buf[96];
      std::snprintf(buf, sizeof(buf), "RM control %s: status 0x%x", what, c.status);
      *err_out = buf;
    }
    return false;
  }
  return true;
}

bool export_display_frm(ExportedCarveout& out, std::string* err_out) {
  if (!DisplayCarveout::check_gb10_device_minor0("/proc/driver/nvidia/gpus", "/sys/bus/pci/devices",
                                                 err_out)) {
    return false;
  }

  int ctl = -1;
  int gpu = -1;
  auto close_client = [&]() {
    if (gpu >= 0) ::close(gpu);
    if (ctl >= 0) ::close(ctl);
    gpu = ctl = -1;
  };

  if (!open_dev("/dev/nvidiactl", true, ctl, err_out) ||
      !open_dev("/dev/nvidia0", true, gpu, err_out)) {
    close_client();
    return false;
  }

  RmApiVersion ver{};
  ver.cmd = kVersionCmdQuery;
  if (!rm_ioctl(ctl, kIoctlCheckVersionStr, &ver, "RM version", err_out)) {
    close_client();
    return false;
  }
  const std::size_t vlen = ::strnlen(ver.version, sizeof(ver.version));
  std::string driver(ver.version, vlen);

  int reg_fd = ctl;
  if (!rm_ioctl(gpu, kIoctlRegisterFd, &reg_fd, "register fd", err_out)) {
    close_client();
    return false;
  }

  std::uint32_t status = 0;
  std::uint32_t h_client = 0;
  if (!rm_try_alloc(ctl, 0, 0, 0, kNv01RootClient, nullptr, 0, "client", status, h_client,
                    err_out) ||
      status != 0) {
    if (status != 0 && err_out) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "RM alloc client: status 0x%x", status);
      *err_out = buf;
    }
    close_client();
    return false;
  }

  struct DevZero {
    std::uint64_t f[7]{};
  };
  RmPadded<DevZero> dev_params{};
  std::uint32_t dummy = 0;
  if (!rm_try_alloc(ctl, h_client, h_client, kHandleDevice, kNv01Device0, &dev_params,
                    static_cast<std::uint32_t>(sizeof(dev_params)), "device", status, dummy,
                    err_out) ||
      status != 0) {
    if (status != 0 && err_out) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "RM alloc device: status 0x%x", status);
      *err_out = buf;
    }
    close_client();
    return false;
  }

  RmPadded<std::uint32_t> sub_params{};
  if (!rm_try_alloc(ctl, h_client, kHandleDevice, kHandleSubdevice, kNv20Subdevice0, &sub_params,
                    static_cast<std::uint32_t>(sizeof(sub_params)), "subdevice", status, dummy,
                    err_out) ||
      status != 0) {
    if (status != 0 && err_out) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "RM alloc subdevice: status 0x%x", status);
      *err_out = buf;
    }
    close_client();
    return false;
  }

  RmCarveoutRegionInfo info{};
  if (!rm_control(ctl, h_client, kHandleSubdevice, kCmdFbGetCarveoutRegionInfo, &info,
                  static_cast<std::uint32_t>(sizeof(info)), "carveout info", err_out)) {
    close_client();
    return false;
  }

  const std::uint32_t n_reg = std::min<std::uint32_t>(info.count, 8u);
  std::uint64_t frm_size = 0;
  for (std::uint32_t i = 0; i < n_reg; ++i) {
    if (info.regions[i].kind == kCarveoutDisplayFrm && info.regions[i].size > 0) {
      frm_size = info.regions[i].size;
      break;
    }
  }
  if (frm_size == 0) {
    if (err_out) *err_out = "driver reports no DISPLAY_FRM carveout";
    close_client();
    return false;
  }

  auto try_scanout = [&](std::uint64_t sz, bool& fit_out, std::string* e_out) -> bool {
    RmPadded<RmMemoryAlloc> mp{};
    mp.params.owner = kRmOwnerTag;
    mp.params.attr = kScanoutAttr;
    mp.params.attr2 = kScanoutAttr2;
    mp.params.size = sz;
    std::uint32_t st = 0;
    std::uint32_t nh = 0;
    if (!rm_try_alloc(ctl, h_client, kHandleDevice, kHandleMemory, kNv01MemorySystem, &mp,
                      static_cast<std::uint32_t>(sizeof(mp)), "scanout memory", st, nh, e_out)) {
      return false;
    }
    if (st == 0) {
      fit_out = true;
      return true;
    }
    if (st == kRmStatusNoMemory) {
      fit_out = false;
      return true;
    }
    if (e_out) {
      char buf[96];
      std::snprintf(buf, sizeof(buf), "RM alloc scanout (%llu B): status 0x%x",
                    static_cast<unsigned long long>(sz), st);
      *e_out = buf;
    }
    return false;
  };

  std::uint64_t alloc_size = 0;
  if (!DisplayCarveout::largest_fit_2mib(frm_size, try_scanout, alloc_size, err_out)) {
    close_client();
    return false;
  }

  int exp_fd = -1;
  if (!open_dev("/dev/nvidiactl", false, exp_fd, err_out)) {
    close_client();
    return false;
  }

  RmExportToFd exp{};
  exp.kind = kExportObjectTypeRm;
  exp.h_device = kHandleDevice;
  exp.h_parent = kHandleDevice;
  exp.h_object = kHandleMemory;
  exp.fd = exp_fd;
  exp.flags = 0;
  if (!rm_control(ctl, h_client, h_client, kCmdOsUnixExportObjectToFd, &exp,
                  static_cast<std::uint32_t>(sizeof(exp)), "export carveout fd", err_out)) {
    ::close(exp_fd);
    close_client();
    return false;
  }

  // Exported RM object outlives the temporary client; close client fds immediately.
  close_client();
  out.fd = exp_fd;
  out.size = alloc_size;
  out.region = frm_size;
  out.driver = std::move(driver);
  return true;
}

bool acquire_host_flock(const std::string& requested_path, bool inheritable, int& lock_fd_out,
                        std::string& actual_path_out, std::string* err_out) {
  auto try_open_lock = [&](const std::string& p) -> int {
    std::error_code ec;
    const auto parent = std::filesystem::path(p).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    const int flags = O_CREAT | O_WRONLY | (inheritable ? 0 : O_CLOEXEC);
    return ::open(p.c_str(), flags, 0666);
  };

  std::string path = requested_path.empty() ? DisplayCarveout::kDefaultLockPath : requested_path;
  int fd = try_open_lock(path);
  if (fd < 0 && requested_path.empty()) {
    path = DisplayCarveout::kFallbackLockPath;
    fd = try_open_lock(path);
  }
  if (fd < 0) {
    if (err_out) *err_out = "open lock " + path + ": " + std::strerror(errno);
    return false;
  }
  if (inheritable) {
    (void)::fcntl(fd, F_SETFD, 0);
  }
  if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
    ::close(fd);
    if (err_out) *err_out = path + " is held: another process owns the display carveout";
    return false;
  }
  lock_fd_out = fd;
  actual_path_out = path;
  return true;
}

bool drop_cap_sys_admin(std::string* err_out) {
  constexpr std::uint32_t kCapSysAdmin = 21u;
  constexpr std::uint32_t kLinuxCapV3 = 0x20080522u;
  struct CapHeader {
    std::uint32_t version;
    int pid;
  } hdr{kLinuxCapV3, 0};
  struct CapData {
    std::uint32_t effective;
    std::uint32_t permitted;
    std::uint32_t inheritable;
  } sets[2]{};

  if (::syscall(SYS_capget, &hdr, sets) != 0) {
    if (err_out) *err_out = std::string("capget: ") + std::strerror(errno);
    return false;
  }
  if ((sets[0].permitted & (1u << kCapSysAdmin)) == 0) {
    (void)::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    return true;
  }
  if (::prctl(PR_CAPBSET_READ, kCapSysAdmin, 0, 0, 0) == 1) {
    if (::prctl(PR_CAPBSET_DROP, kCapSysAdmin, 0, 0, 0) != 0) {
      if (err_out) *err_out = std::string("PR_CAPBSET_DROP: ") + std::strerror(errno);
      return false;
    }
  }
  const std::uint32_t mask = ~(1u << kCapSysAdmin);
  sets[0].effective &= mask;
  sets[0].permitted &= mask;
  sets[0].inheritable &= mask;
  if (::syscall(SYS_capset, &hdr, sets) != 0) {
    if (err_out) *err_out = std::string("capset: ") + std::strerror(errno);
    return false;
  }
  return true;
}

// Dynamic CUDA Driver VMM bindings (zero link-time dependency on libcuda.so).
struct CudaVmmApi {
  using CuResult = int;
  using CuDevice = int;
  using CuDevicePtr = std::uint64_t;
  using CuMemHandle = std::uint64_t;

  struct AccessDesc {
    std::uint32_t location_type;
    std::int32_t location_id;
    std::uint32_t flags;
  };

  void* lib{nullptr};
  CuResult (*cuCtxGetDevice)(CuDevice*){nullptr};
  CuResult (*cuMemImportFromShareableHandle)(CuMemHandle*, void*, std::uint32_t){nullptr};
  CuResult (*cuMemAddressReserve)(CuDevicePtr*, std::size_t, std::size_t, CuDevicePtr,
                                  std::uint64_t){nullptr};
  CuResult (*cuMemMap)(CuDevicePtr, std::size_t, std::size_t, CuMemHandle, std::uint64_t){nullptr};
  CuResult (*cuMemRelease)(CuMemHandle){nullptr};
  CuResult (*cuMemSetAccess)(CuDevicePtr, std::size_t, const AccessDesc*, std::size_t){nullptr};
  CuResult (*cuMemUnmap)(CuDevicePtr, std::size_t){nullptr};
  CuResult (*cuMemAddressFree)(CuDevicePtr, std::size_t){nullptr};
  CuResult (*cuMemsetD8)(CuDevicePtr, std::uint8_t, std::size_t){nullptr};

  bool load(std::string* err_out) {
    if (lib) return true;
    lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = ::dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
      if (err_out) *err_out = "dlopen(libcuda.so.1) failed";
      return false;
    }
    auto sym = [&](const char* name, auto& fn) -> bool {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(::dlsym(lib, name));
      if (!fn && err_out) *err_out = std::string("missing CUDA driver symbol: ") + name;
      return fn != nullptr;
    };
    return sym("cuCtxGetDevice", cuCtxGetDevice) &&
           sym("cuMemImportFromShareableHandle", cuMemImportFromShareableHandle) &&
           sym("cuMemAddressReserve", cuMemAddressReserve) &&
           sym("cuMemMap", cuMemMap) &&
           sym("cuMemRelease", cuMemRelease) &&
           sym("cuMemSetAccess", cuMemSetAccess) &&
           sym("cuMemUnmap", cuMemUnmap) &&
           sym("cuMemAddressFree", cuMemAddressFree) &&
           sym("cuMemsetD8_v2", cuMemsetD8);
  }
};

CudaVmmApi& vmm_api() {
  static CudaVmmApi api;
  return api;
}

#endif  // __linux__

}  // namespace

DisplayCarveout& DisplayCarveout::instance() noexcept {
  static DisplayCarveout inst;
  return inst;
}

DisplayCarveout::~DisplayCarveout() { shutdown(); }

bool DisplayCarveout::check_gb10_device_minor0(const std::string& proc_gpus_dir,
                                               const std::string& pci_devices_dir,
                                               std::string* err_out) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::exists(proc_gpus_dir, ec)) {
    if (err_out) *err_out = "missing " + proc_gpus_dir + " (no NVIDIA kernel driver)";
    return false;
  }
  for (const auto& ent : fs::directory_iterator(proc_gpus_dir, ec)) {
    if (!ent.is_directory(ec)) continue;
    const std::string info = read_small_file(ent.path() / "information");
    bool is_minor0 = false;
    std::istringstream iss(info);
    std::string line;
    while (std::getline(iss, line)) {
      const auto colon = line.find(':');
      if (colon == std::string::npos) continue;
      if (trim_ascii(line.substr(0, colon)) == "Device Minor" &&
          trim_ascii(line.substr(colon + 1)) == "0") {
        is_minor0 = true;
        break;
      }
    }
    if (!is_minor0) continue;

    const fs::path pci = fs::path(pci_devices_dir) / ent.path().filename();
    const std::string vendor = trim_ascii(read_small_file(pci / "vendor"));
    const std::string device = trim_ascii(read_small_file(pci / "device"));
    if (vendor != "0x10de" || device != "0x2e12") {
      if (err_out) {
        *err_out = "display carveout requires GB10 (0x10de:0x2e12), nvidia0 is " + vendor + ":" +
                   device;
      }
      return false;
    }
    return true;
  }
  if (err_out) *err_out = "could not identify /dev/nvidia0 PCI identity";
  return false;
}

bool DisplayCarveout::largest_fit_2mib(
    std::uint64_t region_bytes,
    const std::function<bool(std::uint64_t, bool& fit_out, std::string* err_out)>& try_alloc,
    std::uint64_t& size_out, std::string* err_out) {
  constexpr std::uint64_t kStep = 2ull << 20;
  const std::uint64_t top = (region_bytes / kStep) * kStep;
  if (top == 0) {
    if (err_out) *err_out = "DISPLAY_FRM carveout region is smaller than 2 MiB";
    return false;
  }
  bool fits_over = false;
  if (!try_alloc(top + kStep, fits_over, err_out)) return false;
  if (fits_over) {
    if (err_out) *err_out = "driver allocated more than DISPLAY_FRM (not scanout heap)";
    return false;
  }
  const std::uint64_t floor_sz = region_bytes / 2;
  for (std::uint64_t sz = top; sz >= floor_sz; sz -= kStep) {
    bool fits = false;
    if (!try_alloc(sz, fits, err_out)) return false;
    if (fits) {
      size_out = sz;
      return true;
    }
    if (sz < kStep) break;
  }
  if (err_out) *err_out = "scanout heap has less than half of DISPLAY_FRM free";
  return false;
}

int DisplayCarveout::export_and_exec(const std::string& lock_path,
                                     const std::vector<std::string>& command_argv,
                                     std::string* err_out) {
  if (command_argv.empty()) {
    if (err_out) *err_out = "display-carveout requires a command after '--'";
    return 2;
  }
#ifndef __linux__
  (void)lock_path;
  if (err_out) *err_out = "display-carveout is a Linux GB10 feature";
  return 1;
#else
  ::unsetenv(kFdEnv);
  ::unsetenv(kSizeEnv);

  int lock_fd = -1;
  std::string actual_lock;
  std::string lend_err;
  if (acquire_host_flock(lock_path, /*inheritable=*/true, lock_fd, actual_lock, &lend_err)) {
    ExportedCarveout exp{};
    if (export_display_frm(exp, &lend_err)) {
      std::fprintf(stderr,
                   "[glitter] display carveout: driver %s, %llu of %llu MiB DISPLAY_FRM lent "
                   "(fd=%d, lock=%s)\n",
                   exp.driver.c_str(), static_cast<unsigned long long>(exp.size >> 20),
                   static_cast<unsigned long long>(exp.region >> 20), exp.fd, actual_lock.c_str());
      const std::string fd_s = std::to_string(exp.fd);
      const std::string sz_s = std::to_string(exp.size);
      ::setenv(kFdEnv, fd_s.c_str(), 1);
      ::setenv(kSizeEnv, sz_s.c_str(), 1);
    } else {
      ::close(lock_fd);
      std::fprintf(stderr, "[glitter] display carveout unavailable (%s); continuing without it\n",
                   lend_err.c_str());
    }
  } else {
    std::fprintf(stderr, "[glitter] display carveout skipped (%s); continuing without it\n",
                 lend_err.c_str());
  }

  std::string cap_err;
  if (!drop_cap_sys_admin(&cap_err)) {
    if (err_out) *err_out = "drop CAP_SYS_ADMIN failed: " + cap_err;
    return 1;
  }

  std::vector<char*> argv_ptrs;
  argv_ptrs.reserve(command_argv.size() + 1);
  for (const auto& s : command_argv) argv_ptrs.push_back(const_cast<char*>(s.c_str()));
  argv_ptrs.push_back(nullptr);
  ::execvp(argv_ptrs[0], argv_ptrs.data());
  if (err_out) *err_out = "exec " + command_argv[0] + " failed: " + std::strerror(errno);
  return 127;
#endif
}

bool DisplayCarveout::init(bool allow_in_process_acquire, const std::string& lock_path,
                           std::string* msg_out) {
  std::lock_guard<std::mutex> lk(mu_);
  if (active_) {
    if (msg_out) *msg_out = status_message_;
    return true;
  }

#if !defined(__linux__) || !GLITTER_HAS_CUDA
  (void)allow_in_process_acquire;
  (void)lock_path;
  initialized_attempted_ = true;
  status_message_ = "display carveout unavailable (non-Linux or CUDA disabled)";
  if (msg_out) *msg_out = status_message_;
  return false;
#else
  const char* env_fd = std::getenv(kFdEnv);
  const char* env_sz = std::getenv(kSizeEnv);
  const char* env_en = std::getenv(kEnableEnv);
  const bool env_enabled = (env_en && std::strcmp(env_en, "1") == 0);
  const bool has_env_fd = (env_fd && env_fd[0] != '\0' && env_sz && env_sz[0] != '\0');

  if (!has_env_fd && !allow_in_process_acquire && !env_enabled) {
    if (msg_out) *msg_out = status_message_;
    return false;
  }
  if (initialized_attempted_ && !has_env_fd) {
    if (msg_out) *msg_out = status_message_;
    return false;
  }
  initialized_attempted_ = true;

  int import_fd = -1;
  std::size_t import_size = 0;
  std::uint64_t region_sz = 0;
  std::string drv;
  std::string err;

  if (has_env_fd) {
    import_fd = std::atoi(env_fd);
    import_size = static_cast<std::size_t>(std::strtoull(env_sz, nullptr, 10));
    if (import_fd < 0 || import_size == 0 || ::fcntl(import_fd, F_GETFD) < 0) {
      status_message_ = "inherited GLITTER_DISPLAY_CARVEOUT_FD is not open";
      if (msg_out) *msg_out = status_message_;
      return false;
    }
    region_sz = import_size;
  } else {
    std::string actual_lock;
    if (!acquire_host_flock(lock_path, /*inheritable=*/false, lock_fd_, actual_lock, &err)) {
      status_message_ = err;
      if (msg_out) *msg_out = status_message_;
      return false;
    }
    ExportedCarveout exp{};
    if (!export_display_frm(exp, &err)) {
      if (lock_fd_ >= 0) {
        ::close(lock_fd_);
        lock_fd_ = -1;
      }
      status_message_ = err;
      if (msg_out) *msg_out = status_message_;
      return false;
    }
    import_fd = exp.fd;
    import_size = static_cast<std::size_t>(exp.size);
    region_sz = exp.region;
    drv = std::move(exp.driver);
  }

  // Ensure primary CUDA context is active before VMM calls.
  (void)cudaFree(nullptr);

  auto& api = vmm_api();
  if (!api.load(&err)) {
    ::close(import_fd);
    status_message_ = err;
    if (msg_out) *msg_out = status_message_;
    return false;
  }

  constexpr std::uint32_t kHandleTypePosixFd = 1u;
  constexpr std::uint32_t kLocationDevice = 1u;
  constexpr std::uint32_t kAccessReadWrite = 3u;
  constexpr std::size_t kAlign2MiB = 2ull << 20;

  int device = 0;
  if (api.cuCtxGetDevice(&device) != 0) {
    ::close(import_fd);
    status_message_ = "cuCtxGetDevice failed";
    if (msg_out) *msg_out = status_message_;
    return false;
  }

  std::uint64_t handle = 0;
  void* os_handle = reinterpret_cast<void*>(static_cast<std::intptr_t>(import_fd));
  const int imp_rc = api.cuMemImportFromShareableHandle(&handle, os_handle, kHandleTypePosixFd);
  ::close(import_fd);
  if (imp_rc != 0) {
    status_message_ = "cuMemImportFromShareableHandle failed (rc=" + std::to_string(imp_rc) + ")";
    if (msg_out) *msg_out = status_message_;
    return false;
  }

  std::uint64_t va = 0;
  if (api.cuMemAddressReserve(&va, import_size, kAlign2MiB, 0, 0) != 0) {
    (void)api.cuMemRelease(handle);
    status_message_ = "cuMemAddressReserve failed";
    if (msg_out) *msg_out = status_message_;
    return false;
  }
  if (api.cuMemMap(va, import_size, 0, handle, 0) != 0) {
    (void)api.cuMemAddressFree(va, import_size);
    (void)api.cuMemRelease(handle);
    status_message_ = "cuMemMap failed";
    if (msg_out) *msg_out = status_message_;
    return false;
  }
  // Mapping holds a reference; drop allocation handle.
  (void)api.cuMemRelease(handle);

  CudaVmmApi::AccessDesc desc{kLocationDevice, device, kAccessReadWrite};
  if (api.cuMemSetAccess(va, import_size, &desc, 1) != 0) {
    (void)api.cuMemUnmap(va, import_size);
    (void)api.cuMemAddressFree(va, import_size);
    status_message_ = "cuMemSetAccess failed";
    if (msg_out) *msg_out = status_message_;
    return false;
  }

  // Zero previous borrower contents.
  if (api.cuMemsetD8(va, 0, import_size) != 0) {
    (void)api.cuMemUnmap(va, import_size);
    (void)api.cuMemAddressFree(va, import_size);
    status_message_ = "cuMemsetD8 zero-fill failed";
    if (msg_out) *msg_out = status_message_;
    return false;
  }

  base_va_ = va;
  capacity_ = import_size;
  used_ = 0;
  region_bytes_ = static_cast<std::size_t>(region_sz);
  driver_version_ = drv;
  regions_.clear();
  regions_.push_back(Region{0, capacity_, true});
  active_ = true;

  char msg[192];
  std::snprintf(msg, sizeof(msg), "mapped %zu MiB DISPLAY_FRM at 0x%llx (L2-cached)",
                capacity_ >> 20, static_cast<unsigned long long>(base_va_));
  status_message_ = msg;
  if (msg_out) *msg_out = status_message_;
  std::fprintf(stderr, "[glitter] DisplayCarveout active: %s\n", status_message_.c_str());
  return true;
#endif
}

std::byte* DisplayCarveout::alloc(std::size_t bytes, std::size_t alignment) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (!active_ || bytes == 0) return nullptr;
  const std::size_t align = std::max(alignment, kAlignBytes);
  const std::size_t size_aligned = align_up(bytes, kAlignBytes);

  for (std::size_t i = 0; i < regions_.size(); ++i) {
    if (!regions_[i].free) continue;
    const std::size_t reg_off = regions_[i].offset;
    const std::size_t reg_end = reg_off + regions_[i].size;
    const std::size_t start = align_up(reg_off, align);
    if (start > reg_end || size_aligned > reg_end - start) continue;

    const std::size_t lead = start - reg_off;
    const std::size_t trail = reg_end - (start + size_aligned);
    std::vector<Region> repl;
    if (lead > 0) repl.push_back(Region{reg_off, lead, true});
    repl.push_back(Region{start, size_aligned, false});
    if (trail > 0) repl.push_back(Region{start + size_aligned, trail, true});

    regions_.erase(regions_.begin() + static_cast<std::ptrdiff_t>(i));
    regions_.insert(regions_.begin() + static_cast<std::ptrdiff_t>(i), repl.begin(), repl.end());
    used_ += size_aligned;
    return reinterpret_cast<std::byte*>(base_va_ + start);
  }
  return nullptr;
}

bool DisplayCarveout::free(std::byte* ptr) noexcept {
  if (!ptr) return false;
  std::lock_guard<std::mutex> lk(mu_);
  if (!active_) return false;
  const auto addr = reinterpret_cast<std::uint64_t>(ptr);
  if (addr < base_va_ || addr >= base_va_ + capacity_) return false;
  const std::size_t off = static_cast<std::size_t>(addr - base_va_);

  bool found = false;
  for (auto& r : regions_) {
    if (!r.free && r.offset == off) {
      r.free = true;
      used_ -= r.size;
      found = true;
      break;
    }
  }
  if (!found) return false;

  std::size_t write = 0;
  for (std::size_t read = 0; read < regions_.size(); ++read) {
    if (write > 0 && regions_[write - 1].free && regions_[read].free) {
      regions_[write - 1].size += regions_[read].size;
    } else {
      regions_[write++] = regions_[read];
    }
  }
  regions_.resize(write);
  return true;
}

bool DisplayCarveout::owns(const std::byte* ptr) const noexcept {
  if (!ptr) return false;
  std::lock_guard<std::mutex> lk(mu_);
  if (!active_) return false;
  const auto addr = reinterpret_cast<std::uint64_t>(ptr);
  return addr >= base_va_ && addr < base_va_ + capacity_;
}

void DisplayCarveout::shutdown() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
#if defined(__linux__) && GLITTER_HAS_CUDA
  if (active_ && base_va_ != 0 && capacity_ > 0) {
    auto& api = vmm_api();
    if (api.lib && api.cuMemUnmap && api.cuMemAddressFree) {
      (void)api.cuMemUnmap(base_va_, capacity_);
      (void)api.cuMemAddressFree(base_va_, capacity_);
    }
  }
  if (lock_fd_ >= 0) {
    ::close(lock_fd_);
    lock_fd_ = -1;
  }
#endif
  active_ = false;
  base_va_ = 0;
  capacity_ = 0;
  used_ = 0;
  regions_.clear();
}

bool DisplayCarveout::active() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return active_;
}

std::size_t DisplayCarveout::capacity_bytes() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return capacity_;
}

std::size_t DisplayCarveout::free_bytes() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return capacity_ - used_;
}

std::size_t DisplayCarveout::largest_free_block() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  std::size_t best = 0;
  for (const auto& r : regions_) {
    if (r.free && r.size > best) best = r.size;
  }
  return best;
}

DisplayCarveout::Stats DisplayCarveout::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return Stats{active_, capacity_, used_, capacity_ - used_, region_bytes_, base_va_,
               driver_version_, status_message_};
}

}  // namespace glitter
