
#define NOMINMAX
#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <OpenImageIO/imageio.h>
#include <OpenImageIO/imagebuf.h>
#include <stdio.h>
#include <exception>

#include <time.h>
#include <thread>
#include <chrono>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <memory>
#include <future>
#include <mutex>
#include <functional>
#include <OpenEXR/ImfMultiPartInputFile.h>
#include <OpenEXR/ImfMultiPartOutputFile.h>
#include <OpenEXR/ImfInputPart.h>
#include <OpenEXR/ImfOutputPart.h>
#include <OpenEXR/ImfChannelList.h>
#include <OpenEXR/ImfFrameBuffer.h>
#include <OpenEXR/ImfHeader.h>
#include <Imath/half.h>
#ifdef _WIN32
#include <windows.h>
#include <winternl.h>
#endif

#define DENOISER_MAJOR_VERSION 4
#define DENOISER_MINOR_VERSION 0
#define DENOISER_PATCH_VERSION 0

// Simple struct to hold information about our images
struct ImageInfo
{
    ImageInfo() = default;
    std::string filename;
    std::string output_filename;
    OIIO::ImageBuf* data;
};

// Our global image handles
ImageInfo g_input_beauty;
ImageInfo g_input_albedo;
ImageInfo g_input_normal;
ImageInfo g_input_motion_vectors;

// Logging verbosity level
int g_verbosity = 2;

// Application start time
std::chrono::high_resolution_clock::time_point g_app_start_time;

// Device count
std::vector<cudaDeviceProp> g_device_props;

// Mutex for thread-safe logging and active async task join pointers for error-path cleanup
std::mutex g_log_mutex;
std::future<void>* g_active_write_future = nullptr;
std::function<void()> g_join_next_future;

void cleanup()
{
    if (g_join_next_future)
    {
        auto fn = std::move(g_join_next_future);
        g_join_next_future = nullptr;
        try { fn(); } catch (...) {}
    }
    if (g_active_write_future)
    {
        std::future<void>* wf = g_active_write_future;
        g_active_write_future = nullptr;
        if (wf->valid())
            try { wf->get(); } catch (...) {}
    }
    if (g_input_beauty.data) delete g_input_beauty.data;
    if (g_input_albedo.data) delete g_input_albedo.data;
    if (g_input_normal.data) delete g_input_normal.data;
    if (g_input_motion_vectors.data) delete g_input_motion_vectors.data;
}

std::string getTime()
{
    std::chrono::duration<double, std::milli> time_span = std::chrono::high_resolution_clock::now() - g_app_start_time;
    double milliseconds = time_span.count();
    int seconds = floor(milliseconds / 1000.0);
    int minutes = floor((float(seconds) / 60.f));
    milliseconds -= seconds * 1000.0;
    seconds -= minutes * 60;
    char s[9];
    sprintf(s, "%02d:%02d:%03d", minutes, seconds, (int)milliseconds);
    return std::string(s);
}

template<typename... Args>
void PrintInfo(const char *c, Args... args)
{
    if (!g_verbosity)
        return;
    char buffer[1024];
    snprintf(buffer, sizeof(buffer), c, args...);
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::cout<<getTime()<<"         | "<<buffer<<std::endl;
}

template<typename... Args>
void PrintWarning(const char *c, Args... args)
{
    char buffer[1024];
    snprintf(buffer, sizeof(buffer), c, args...);
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::cerr<<getTime()<<" WARNING | "<<buffer<<std::endl;
}

template<typename... Args>
void PrintError(const char *c, Args... args)
{
    char buffer[1024];
    snprintf(buffer, sizeof(buffer), c, args...);
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::cerr<<getTime()<<" ERROR   | "<<buffer<<std::endl;
}

#ifdef _WIN32
int getSysOpType()
{
    int ret = 0;
    NTSTATUS(WINAPI *RtlGetVersion)(LPOSVERSIONINFOEXW);
    OSVERSIONINFOEXW osInfo;

    *(FARPROC*)&RtlGetVersion = GetProcAddress(GetModuleHandleA("ntdll"), "RtlGetVersion");

    if (NULL != RtlGetVersion)
    {
        osInfo.dwOSVersionInfoSize = sizeof(osInfo);
        RtlGetVersion(&osInfo);
        ret = osInfo.dwMajorVersion;
    }
    return ret;
}
#endif

void exitfunc(int exit_code)
{
#ifdef _WIN32
    if (getSysOpType() < 10)
    {
        HANDLE tmpHandle = OpenProcess(PROCESS_ALL_ACCESS, TRUE, GetCurrentProcessId());
        if (tmpHandle != NULL)
        {
            PrintInfo("terminating...");
            std::this_thread::sleep_for(std::chrono::seconds(1)); // delay 1s
            TerminateProcess(tmpHandle, 0);
        }
    }
#endif
	exit(exit_code);
}

inline void cudaCheckReportError(cudaError_t result, char const *const func, const char *const file, int const line)
{
    if (result)
    {
        PrintError("CUDA error at %s:%d code=%d(%s) \"%s\"", file, line, static_cast<unsigned int>(result), cudaGetErrorName(result), func);
        cleanup();
        exitfunc(EXIT_FAILURE);
    }
}

// This will output the proper CUDA error strings in the event
// that a CUDA host call returns an error
#define CU_CHECK(val) cudaCheckReportError((val), #val, __FILE__, __LINE__)

inline void optixCheckReportError(OptixResult result, char const *const func, const char *const file, int const line)
{
    if (result != OPTIX_SUCCESS)
    {
        PrintError("OptiX error at %s:%d code=%d(%s) \"%s\"", file, line, static_cast<unsigned int>(result), optixGetErrorName(result), func);
        cleanup();
        exitfunc(EXIT_FAILURE);
    }
}

// This will output the proper OptiX error strings in the event
// that a OptiX host call returns an error
#define OPTIX_CHECK(val) optixCheckReportError((val), #val, __FILE__, __LINE__)

inline void imageConvertFormat(float* in_ptr, uint8_t in_size, float* out_ptr, uint8_t out_size, unsigned int width, unsigned int height)
{
    const size_t copy_count = std::min(in_size, out_size);
    for (unsigned int y=0; y<height; y++)
    for (unsigned int x=0; x<width; x++)
    {
        memcpy(out_ptr, in_ptr, sizeof(float) * copy_count);
        out_ptr += out_size;
        in_ptr += in_size;
    }
}

inline int channelOrderRank(const std::string& ch_name)
{
    const size_t dot = ch_name.find_last_of('.');
    const std::string suffix = (dot == std::string::npos) ? ch_name : ch_name.substr(dot + 1);
    if (suffix == "R" || suffix == "r" || suffix == "X" || suffix == "x" || suffix == "U" || suffix == "u") return 0;
    if (suffix == "G" || suffix == "g" || suffix == "Y" || suffix == "y" || suffix == "V" || suffix == "v") return 1;
    if (suffix == "B" || suffix == "b" || suffix == "Z" || suffix == "z") return 2;
    if (suffix == "A" || suffix == "a") return 3;
    return 4;
}

inline std::vector<int> resolveChannels(const OIIO::ImageSpec& spec, const std::string& selector, int max_channels)
{
    std::vector<int> indices;
    const auto& names = spec.channelnames;

    if (selector.find(',') != std::string::npos)
    {
        std::stringstream ss(selector);
        std::string token;
        while (std::getline(ss, token, ','))
        {
            bool found = false;
            for (int i = 0; i < (int)names.size(); ++i)
            {
                if (names[i] == token)
                {
                    indices.push_back(i);
                    found = true;
                    break;
                }
            }
            if (!found)
                return {};
        }
    }
    else
    {
        const std::string prefix = selector + ".";
        for (int i = 0; i < (int)names.size(); ++i)
        {
            if (names[i] == selector || names[i].rfind(prefix, 0) == 0)
                indices.push_back(i);
        }
        std::stable_sort(indices.begin(), indices.end(), [&](int a, int b) {
            return channelOrderRank(names[a]) < channelOrderRank(names[b]);
        });
    }

    if ((int)indices.size() > max_channels)
        indices.resize(max_channels);
    return indices;
}

inline std::vector<int> resolveDefaultBeautyChannels(const OIIO::ImageSpec& spec, int max_channels)
{
    const auto& names = spec.channelnames;
    std::vector<int> rgb;
    for (const char* target : {"R", "G", "B", "A"})
    {
        if ((int)rgb.size() >= max_channels)
            break;
        for (int i = 0; i < (int)names.size(); ++i)
        {
            if (names[i] == target)
            {
                rgb.push_back(i);
                break;
            }
        }
    }
    if (rgb.size() >= 3)
        return rgb;

    const int count = std::min((int)spec.nchannels, max_channels);
    std::vector<int> fallback(count);
    for (int i = 0; i < count; ++i)
        fallback[i] = i;
    return fallback;
}

struct ChannelSelection
{
    int subimage = -1;
    std::vector<int> channels;
    bool valid() const { return subimage >= 0 && !channels.empty(); }
};

inline bool loadSubimages(const std::string& path, std::vector<std::unique_ptr<OIIO::ImageBuf>>& parts)
{
    parts.clear();
    auto first = std::make_unique<OIIO::ImageBuf>(path);
    if (!first->init_spec(path, 0, 0))
    {
        PrintError("Failed to load image %s", path.c_str());
        PrintError("[OIIO]: %s", first->geterror().c_str());
        return false;
    }
    const int nsub = std::max(1, first->nsubimages());
    parts.push_back(std::move(first));
    for (int s = 1; s < nsub; ++s)
    {
        auto buf = std::make_unique<OIIO::ImageBuf>(path);
        if (!buf->init_spec(path, s, 0))
        {
            PrintError("Failed to load subimage %d of %s", s, path.c_str());
            PrintError("[OIIO]: %s", buf->geterror().c_str());
            parts.clear();
            return false;
        }
        parts.push_back(std::move(buf));
    }
    return true;
}

inline std::vector<int> sortedAllChannels(const OIIO::ImageSpec& spec, int max_channels)
{
    std::vector<int> idx(spec.nchannels);
    for (int i = 0; i < (int)spec.nchannels; ++i)
        idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        return channelOrderRank(spec.channelnames[a]) < channelOrderRank(spec.channelnames[b]);
    });
    if ((int)idx.size() > max_channels)
        idx.resize(max_channels);
    return idx;
}

inline ChannelSelection resolveInSubimages(const std::vector<std::unique_ptr<OIIO::ImageBuf>>& parts,
                                           const std::string& selector, int max_channels)
{
    const std::string dot_suffix = "." + selector;
    // Match multipart EXR subimage name first (exact or ".<selector>" suffix, e.g. "ViewLayer.Denoising Albedo")
    for (int s = 0; s < (int)parts.size(); ++s)
    {
        const OIIO::ImageSpec& spec = parts[s]->spec();
        const std::string subname = spec.get_string_attribute("oiio:subimagename");
        if (!subname.empty() &&
            (subname == selector ||
             (subname.size() > dot_suffix.size() &&
              subname.compare(subname.size() - dot_suffix.size(), dot_suffix.size(), dot_suffix) == 0)))
        {
            auto ch = sortedAllChannels(spec, max_channels);
            if (!ch.empty())
                return {s, ch};
        }
    }
    // Otherwise match channel prefix or comma-separated list inside any subimage
    for (int s = 0; s < (int)parts.size(); ++s)
    {
        auto ch = resolveChannels(parts[s]->spec(), selector, max_channels);
        if (!ch.empty())
            return {s, ch};
    }
    return {};
}

struct RendererDefaults
{
    const char* name;
    std::vector<const char*> beauty;
    std::vector<const char*> albedo;
    std::vector<const char*> normal;
    std::vector<const char*> motion;
};

inline RendererDefaults detectRendererDefaults(const OIIO::ImageSpec& spec)
{
    bool is_arnold = !spec.get_string_attribute("arnold/version").empty();
    bool is_blender = !spec.get_string_attribute("BlenderMultiChannel").empty() ||
                      spec.get_string_attribute("Software").rfind("Blender", 0) == 0;
    if (!is_arnold && !is_blender)
    {
        for (const auto& attr : spec.extra_attribs)
        {
            const std::string key = attr.name().string();
            if (key.rfind("arnold/", 0) == 0) { is_arnold = true; break; }
            if (key.rfind("cycles.", 0) == 0) { is_blender = true; break; }
        }
    }

    if (is_arnold)
        return {
            "Arnold",
            {"RGBA", "beauty"},
            {"denoise_albedo", "denoise_albedo_noice", "albedo", "diffuse_albedo"},
            {"N", "N_noice", "normal"},
            {"motionvector", "motion", "mv"}
        };
    if (is_blender)
        return {
            "Blender",
            {"Combined", "Beauty", "RGBA"},
            {"Denoising Albedo", "Diffuse Color", "albedo"},
            {"Denoising Normal", "Normal", "N"},
            {"Vector", "motion", "mv"}
        };
    return {
        "Generic",
        {"Combined", "Beauty", "beauty", "RGBA"},
        {"Denoising Albedo", "denoise_albedo", "albedo", "diffuse_albedo", "Diffuse Color"},
        {"Denoising Normal", "normal", "N", "Normal"},
        {"motion", "mv", "motionvector", "Vector", "velocity"}
    };
}

inline ChannelSelection resolveAnyInSubimages(const std::vector<std::unique_ptr<OIIO::ImageBuf>>& parts,
                                              const std::vector<const char*>& candidates, int max_channels)
{
    for (const char* name : candidates)
    {
        auto sel = resolveInSubimages(parts, name, max_channels);
        if (sel.valid())
            return sel;
    }
    return {};
}

inline bool writeMultipartExrRawCopy(const std::string& in_path,
                                     const std::string& out_path,
                                     const std::vector<std::string>& beauty_ch_names,
                                     int override_subimage,
                                     const std::vector<float>& override_pixels)
{
    try
    {
        Imf::MultiPartInputFile in(in_path.c_str());
        const int nparts = in.parts();
        if (override_subimage < 0 || override_subimage >= nparts)
            return false;

        std::vector<Imf::Header> headers;
        headers.reserve(nparts);
        for (int p = 0; p < nparts; ++p)
            headers.push_back(in.header(p));

        if (headers[override_subimage].hasTileDescription())
            return false;

        Imf::MultiPartOutputFile out(out_path.c_str(), headers.data(), nparts);
        for (int p = 0; p < nparts; ++p)
        {
            Imf::OutputPart out_part(out, p);
            if (p != override_subimage)
            {
                Imf::InputPart in_part(in, p);
                out_part.copyPixels(in_part);
            }
            else
            {
                const Imf::Header& hdr = headers[p];
                const Imath::Box2i& dw = hdr.dataWindow();
                const int w = dw.max.x - dw.min.x + 1;
                const int h = dw.max.y - dw.min.y + 1;
                const size_t npixels = static_cast<size_t>(w) * h;
                const size_t total_ch = beauty_ch_names.size();
                const size_t x_stride = sizeof(float) * total_ch;
                const size_t y_stride = x_stride * w;
                const char* base = reinterpret_cast<const char*>(override_pixels.data())
                                   - dw.min.x * x_stride - dw.min.y * y_stride;

                // Keep per-channel HALF staging buffers alive until writePixels() finishes
                std::vector<std::vector<half>> half_planes;
                half_planes.reserve(total_ch);
                Imf::FrameBuffer fb;
                for (size_t c = 0; c < total_ch; ++c)
                {
                    const char* cname = beauty_ch_names[c].c_str();
                    const Imf::Channel* ch = hdr.channels().findChannel(cname);
                    if (ch && ch->type == Imf::HALF)
                    {
                        half_planes.emplace_back(npixels);
                        half* dst = half_planes.back().data();
                        for (size_t i = 0; i < npixels; ++i)
                            dst[i] = static_cast<half>(override_pixels[i * total_ch + c]);
                        const size_t hx = sizeof(half);
                        const size_t hy = hx * w;
                        char* hbase = reinterpret_cast<char*>(dst) - dw.min.x * hx - dw.min.y * hy;
                        fb.insert(cname, Imf::Slice(Imf::HALF, hbase, hx, hy));
                    }
                    else
                    {
                        fb.insert(cname,
                                  Imf::Slice(Imf::FLOAT, const_cast<char*>(base + c * sizeof(float)), x_stride, y_stride));
                    }
                }
                out_part.setFrameBuffer(fb);
                out_part.writePixels(h);
            }
        }
        return true;
    }
    catch (const std::exception& e)
    {
        PrintError("OpenEXR raw copy failed (%s), falling back to OIIO", e.what());
        return false;
    }
}

inline bool writeMultipartImage(const std::string& out_path,
                                 const std::vector<std::unique_ptr<OIIO::ImageBuf>>& parts,
                                 int override_subimage = -1,
                                 const std::vector<float>* override_pixels = nullptr,
                                 const std::string& in_path = {})
{
    // Raw-copy untouched multipart EXR subimages with zero decode/re-encode
    if (parts.size() > 1 && !in_path.empty() && override_subimage >= 0 && override_pixels)
    {
        const std::string ext = std::filesystem::path(out_path).extension().string();
        if (ext == ".exr" || ext == ".EXR")
        {
            const auto& ch_names = parts[override_subimage]->spec().channelnames;
            if (writeMultipartExrRawCopy(in_path, out_path, ch_names, override_subimage, *override_pixels))
                return true;
        }
    }

    auto out = OIIO::ImageOutput::create(out_path);
    if (!out)
    {
        PrintError("Could not create output writer for %s", out_path.c_str());
        return false;
    }

    if (parts.size() <= 1)
    {
        const OIIO::ImageSpec& spec = parts[0]->spec();
        if (!out->open(out_path, spec))
        {
            PrintError("[OIIO]: %s", out->geterror().c_str());
            return false;
        }
        bool ok = false;
        if (override_subimage == 0 && override_pixels)
            ok = out->write_image(OIIO::TypeDesc::FLOAT, override_pixels->data());
        else
        {
            const OIIO::ROI roi = OIIO::get_roi(spec);
            std::vector<float> pixels(static_cast<size_t>(roi.width()) * roi.height() * spec.nchannels);
            ok = parts[0]->get_pixels(roi, OIIO::TypeDesc::FLOAT, pixels.data()) &&
                 out->write_image(OIIO::TypeDesc::FLOAT, pixels.data());
        }
        if (!ok)
            PrintError("[OIIO]: %s", out->geterror().c_str());
        return out->close() && ok;
    }

    std::vector<OIIO::ImageSpec> specs;
    specs.reserve(parts.size());
    for (const auto& p : parts)
        specs.push_back(p->spec());

    if (!out->open(out_path, (int)specs.size(), specs.data()))
    {
        PrintError("[OIIO]: %s", out->geterror().c_str());
        return false;
    }

    std::unique_ptr<OIIO::ImageInput> in;
    if (!in_path.empty())
        in = OIIO::ImageInput::open(in_path);

    for (size_t s = 0; s < parts.size(); ++s)
    {
        if (s > 0 && !out->open(out_path, specs[s], OIIO::ImageOutput::AppendSubimage))
        {
            PrintError("[OIIO]: %s", out->geterror().c_str());
            return false;
        }
        bool ok = false;
        if ((int)s == override_subimage && override_pixels)
            ok = out->write_image(OIIO::TypeDesc::FLOAT, override_pixels->data());
        else if (in && in->seek_subimage((int)s, 0))
            ok = out->copy_image(in.get());
        else
        {
            const OIIO::ImageSpec& spec = parts[s]->spec();
            const OIIO::ROI roi = OIIO::get_roi(spec);
            std::vector<float> pixels(static_cast<size_t>(roi.width()) * roi.height() * spec.nchannels);
            ok = parts[s]->get_pixels(roi, OIIO::TypeDesc::FLOAT, pixels.data()) &&
                 out->write_image(OIIO::TypeDesc::FLOAT, pixels.data());
        }
        if (!ok)
        {
            PrintError("[OIIO]: %s", out->geterror().c_str());
            return false;
        }
    }
    if (in)
        in->close();
    return out->close();
}

inline std::string formatChannelList(const OIIO::ImageSpec& spec, const std::vector<int>& channels)
{
    std::string out;
    for (size_t i = 0; i < channels.size(); ++i)
    {
        if (i) out += ", ";
        out += spec.channelnames[channels[i]];
    }
    return out;
}

inline bool readChannels(OIIO::ImageBuf& buf, const OIIO::ROI& roi, const std::vector<int>& channels, std::vector<float>& out)
{
    const size_t npixels = static_cast<size_t>(roi.width()) * roi.height();
    const int total_ch = roi.nchannels();
    std::vector<float> all(npixels * total_ch);
    if (!buf.get_pixels(roi, OIIO::TypeDesc::FLOAT, all.data()))
        return false;

    if ((int)channels.size() == total_ch)
    {
        bool identity = true;
        for (int c = 0; c < total_ch; ++c)
            if (channels[c] != c) { identity = false; break; }
        if (identity)
        {
            out = std::move(all);
            return true;
        }
    }

    out.resize(npixels * channels.size());
    for (size_t i = 0; i < npixels; ++i)
        for (size_t c = 0; c < channels.size(); ++c)
            out[i * channels.size() + c] = all[i * total_ch + channels[c]];
    return true;
}

inline bool writeChannels(OIIO::ImageBuf& buf, const OIIO::ROI& roi, const std::vector<int>& channels, const std::vector<float>& src)
{
    const size_t npixels = static_cast<size_t>(roi.width()) * roi.height();
    const int total_ch = roi.nchannels();

    if ((int)channels.size() == total_ch)
    {
        bool identity = true;
        for (int c = 0; c < total_ch; ++c)
            if (channels[c] != c) { identity = false; break; }
        if (identity)
            return buf.set_pixels(roi, OIIO::TypeDesc::FLOAT, src.data());
    }

    std::vector<float> all(npixels * total_ch);
    if (!buf.get_pixels(roi, OIIO::TypeDesc::FLOAT, all.data()))
        return false;

    for (size_t i = 0; i < npixels; ++i)
        for (size_t c = 0; c < channels.size(); ++c)
            all[i * total_ch + channels[c]] = src[i * channels.size() + c];

    return buf.set_pixels(roi, OIIO::TypeDesc::FLOAT, all.data());
}

inline std::string expandFramePattern(const std::string& pattern, int frame)
{
    // Support hash padding: frame.####.exr -> frame.0001.exr
    const size_t hash_pos = pattern.find('#');
    if (hash_pos != std::string::npos)
    {
        size_t hash_end = hash_pos;
        while (hash_end < pattern.size() && pattern[hash_end] == '#')
            hash_end++;
        std::ostringstream oss;
        oss << std::setw((int)(hash_end - hash_pos)) << std::setfill('0') << frame;
        return pattern.substr(0, hash_pos) + oss.str() + pattern.substr(hash_end);
    }

    // Support printf integer padding: frame.%04d.exr or frame.%d.exr
    const size_t pct_pos = pattern.find('%');
    if (pct_pos != std::string::npos)
    {
        size_t p = pct_pos + 1;
        while (p < pattern.size() && std::isdigit((unsigned char)pattern[p]))
            p++;
        if (p < pattern.size() && pattern[p] == 'd')
        {
            const std::string fmt = pattern.substr(pct_pos, p - pct_pos + 1);
            char buf[64];
            snprintf(buf, sizeof(buf), fmt.c_str(), frame);
            return pattern.substr(0, pct_pos) + buf + pattern.substr(p + 1);
        }
    }

    return pattern;
}

inline bool hasFramePattern(const std::string& pattern)
{
    return expandFramePattern(pattern, 0) != expandFramePattern(pattern, 1);
}

inline std::vector<int> discoverSequenceFrames(const std::string& pattern)
{
    const std::filesystem::path p(pattern);
    const std::filesystem::path dir = p.has_parent_path() ? p.parent_path() : std::filesystem::path(".");
    const std::string fname = p.filename().string();

    size_t tok_start = std::string::npos, tok_end = std::string::npos;
    const size_t hash_pos = fname.find('#');
    if (hash_pos != std::string::npos)
    {
        tok_start = hash_pos;
        tok_end = hash_pos;
        while (tok_end < fname.size() && fname[tok_end] == '#')
            tok_end++;
    }
    else
    {
        const size_t pct_pos = fname.find('%');
        if (pct_pos != std::string::npos)
        {
            size_t q = pct_pos + 1;
            while (q < fname.size() && std::isdigit((unsigned char)fname[q]))
                q++;
            if (q < fname.size() && fname[q] == 'd')
            {
                tok_start = pct_pos;
                tok_end = q + 1;
            }
        }
    }

    std::vector<int> frames;
    if (tok_start == std::string::npos || !std::filesystem::is_directory(dir))
        return frames;

    const std::string prefix = fname.substr(0, tok_start);
    const std::string suffix = fname.substr(tok_end);
    for (const auto& entry : std::filesystem::directory_iterator(dir))
    {
        if (!entry.is_regular_file())
            continue;
        const std::string name = entry.path().filename().string();
        if (name.size() <= prefix.size() + suffix.size())
            continue;
        if (name.rfind(prefix, 0) != 0)
            continue;
        if (name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
            continue;
        const std::string mid = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
        bool all_digits = true;
        for (unsigned char ch : mid)
            if (!std::isdigit(ch)) { all_digits = false; break; }
        if (all_digits)
            frames.push_back(std::stoi(mid));
    }
    std::sort(frames.begin(), frames.end());
    frames.erase(std::unique(frames.begin(), frames.end()), frames.end());
    return frames;
}

inline bool loadImageBuf(ImageInfo& info, const std::string& path, const char* label)
{
    if (info.data)
    {
        delete info.data;
        info.data = nullptr;
    }
    info.filename = path;
    if (g_verbosity >= 2)
        PrintInfo("%s: %s", label, path.c_str());
    info.data = new OIIO::ImageBuf(path);
    if (info.data->init_spec(path, 0, 0))
    {
        if (g_verbosity >= 2)
            PrintInfo("Loaded successfully");
        return true;
    }
    PrintError("Failed to load %s", label);
    PrintError("[OIIO]: %s", info.data->geterror().c_str());
    return false;
}

struct FileSpec
{
    std::string path;
    std::string beauty;
    std::string albedo;
    std::string normal;
    std::string motion;
};

inline bool parseFileSpec(const std::string& raw, FileSpec& spec, std::string& err)
{
    size_t search_from = (raw.size() >= 2 && std::isalpha((unsigned char)raw[0]) && raw[1] == ':') ? 2 : 0;
    size_t colon = raw.find(':', search_from);
    spec.path = (colon == std::string::npos) ? raw : raw.substr(0, colon);
    if (spec.path.empty())
    {
        err = "Empty file path in '" + raw + "'";
        return false;
    }
    if (colon == std::string::npos)
        return true;
    std::stringstream ss(raw.substr(colon + 1));
    std::string token;
    while (std::getline(ss, token, ':'))
    {
        if (token.empty()) continue;
        size_t eq = token.find('=');
        if (eq == std::string::npos)
        {
            err = "Expected key=layer in '" + token + "' (keys: b, a, N, mv)";
            return false;
        }
        const std::string key = token.substr(0, eq);
        const std::string val = token.substr(eq + 1);
        if (val.empty())
        {
            err = "Empty layer/channel value for key '" + key + "'";
            return false;
        }
        if (key == "b") spec.beauty = val;
        else if (key == "a") spec.albedo = val;
        else if (key == "N" || key == "n") spec.normal = val;
        else if (key == "mv") spec.motion = val;
        else
        {
            err = "Unknown AOV key '" + key + "' (expected: b, a, N, mv)";
            return false;
        }
    }
    return true;
}

void printParams()
{
    int old_verbosity = g_verbosity;
    g_verbosity = 1;
    PrintInfo("Command line parameters");
    PrintInfo("-v [int]         : log verbosity level 0:disabled 1:simple 2:full (default 2)");
    PrintInfo("-i [spec]        : input image or sequence (# / %%0Xd)[:b=...:a=...:N=...:mv=...]");
    PrintInfo("-g/--guides [spec]: companion guide EXR(s)[:a=...:N=...:mv=...] (repeatable)");
    PrintInfo("-s [int]         : start frame for sequence denoising (optional; auto-detected from -i)");
    PrintInfo("-e [int]         : end frame for sequence denoising (optional; auto-detected from -i)");
    PrintInfo("-o [string]      : output image or folder (reuses input filename when folder)");
    PrintInfo("-os [string]     : output suffix appended before extension");
    PrintInfo("-m/--mode [str]  : temporal (default), spatial (albedo+normal), or beauty (no AOVs)");
    PrintInfo("-bo/--beauty-only: output only denoised beauty (R,G,B[,A]), preserving input bit depth");
    PrintInfo("-t/--temp-dir [p]: stage writes to local temp dir first (path optional; defaults to OS temp)");
    PrintInfo("-b [float]       : blend amount (default 0)");
    PrintInfo("-gpu [int]       : select which GPU to use (default 0)");
    PrintInfo("-h/--help        : list command line parameters");
    g_verbosity = old_verbosity;
}

bool discoverDevices()
{
    //Lets test some cuda stuff
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count))
    {
        PrintError("Failed to get device information");
        return false;
    }
    PrintInfo("Found %d CUDA device(s)", device_count);
    if(device_count == 0){
        PrintError("No Nvidia GPUs found");
        return false;
    }
    for (int i=0; i < device_count; i++)
    {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        PrintInfo("GPU %d: %s (compute %d.%d) with %dMB memory", i, prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1024 / 1024);
        g_device_props.push_back(prop);
    }
    return true;
}

int main(int argc, char *argv[])
{
    g_app_start_time = std::chrono::high_resolution_clock::now();
    if (argc > 1)
    {
        for (int i=1; i<argc; i++)
        {
            if (strcmp(argv[i], "-v"))
                continue;
            i++;
            if (i >= argc)
            {
               PrintError("incorrect number of arguments for flag -v");
               exitfunc(EXIT_FAILURE);
            }
            g_verbosity = std::stoi(std::string ( argv[i] ));
            break;
        }
    }
    PrintInfo("Launching Nvidia AI Denoiser command line app v%d.%d.%d", DENOISER_MAJOR_VERSION, DENOISER_MINOR_VERSION, DENOISER_PATCH_VERSION);
    PrintInfo("Created by Declan Russell (25/12/2017 ~ Merry Christmas!)");

    if (!discoverDevices())
        exitfunc(EXIT_FAILURE);

    OptixResult result = optixInit();
    if (result != OPTIX_SUCCESS)
    {
        // TODO: It would be nice to get the actual error string here, but how do
        //       we get that if we can't dlopen OptiX?
        PrintError("Cannot initialize OptiX library (%d)", result);
        exitfunc(EXIT_FAILURE);
    }

    bool b_loaded, n_loaded, a_loaded, mv_loaded;
    b_loaded = n_loaded = a_loaded = mv_loaded = false;

    // Pass our command line args
    std::string out_suffix;
    std::string beauty_ch_sel, albedo_ch_sel, normal_ch_sel, mv_ch_sel;
    std::string beauty_pattern, albedo_pattern, normal_pattern, mv_pattern, output_pattern;
    FileSpec input_spec;
    std::vector<FileSpec> guide_specs;
    std::string temp_dir;
    bool use_temp_dir = false;
    int frame_start = 0, frame_end = 0;
    bool has_start = false, has_end = false;
    float blend = 0.f;
    unsigned int selected_device_id = 0;
    bool beauty_only = false;
    bool force_spatial = false;
    bool no_aovs = false;
    if (argc == 1)
    {
        printParams();
        exitfunc(EXIT_SUCCESS);
    }
    auto requireNextArg = [&](int& idx, const std::string& flag) -> const char* {
        if (idx + 1 >= argc)
        {
            PrintError("Missing value for flag %s", flag.c_str());
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
        return argv[++idx];
    };
    for (int i=1; i<argc; i++)
    {
        const std::string arg( argv[i] );
        if (arg == "-i")
        {
            std::string err;
            if (!parseFileSpec(std::string(requireNextArg(i, arg)), input_spec, err))
            {
                PrintError("Invalid -i spec: %s", err.c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            beauty_pattern = input_spec.path;
            beauty_ch_sel = input_spec.beauty;
            albedo_ch_sel = input_spec.albedo;
            normal_ch_sel = input_spec.normal;
            mv_ch_sel = input_spec.motion;
        }
        else if (arg == "-s")
        {
            frame_start = std::stoi(std::string(requireNextArg(i, arg)));
            has_start = true;
        }
        else if (arg == "-e")
        {
            frame_end = std::stoi(std::string(requireNextArg(i, arg)));
            has_end = true;
        }
        else if(arg == "-o")
        {
            output_pattern = std::string(requireNextArg(i, arg));
            g_input_beauty.output_filename = output_pattern;
            if (g_verbosity >= 2)
                PrintInfo("Output image: %s", g_input_beauty.output_filename.c_str());
        }
        else if(arg == "-os")
        {
            out_suffix = std::string(requireNextArg(i, arg));
            if (g_verbosity >= 2)
                PrintInfo("Output suffix: %s", out_suffix.c_str());
        }
        else if (arg == "-b")
        {
            std::string blend_string(requireNextArg(i, arg));
            blend = std::stof(blend_string);
            if (g_verbosity >= 2)
                PrintInfo("Blend amount: %f", blend);
        }
        else if (arg == "-gpu")
        {
            std::string gpu_string(requireNextArg(i, arg));
            int gpu = std::stoi(gpu_string);
            if (gpu < 0 || gpu >= (int)g_device_props.size())
            {
                PrintError("GPU ID %d does not match any known GPU", gpu);
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            selected_device_id = (unsigned int)gpu;
        }
        else if (arg == "-g" || arg == "--guides")
        {
            FileSpec gs;
            std::string err;
            if (!parseFileSpec(std::string(requireNextArg(i, arg)), gs, err))
            {
                PrintError("Invalid -g spec: %s", err.c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            guide_specs.push_back(std::move(gs));
        }
        else if (arg == "-t" || arg == "--temp-dir")
        {
            use_temp_dir = true;
            if (i + 1 < argc && argv[i + 1][0] != '-')
            {
                i++;
                temp_dir = std::string( argv[i] );
            }
            else
            {
                temp_dir = (std::filesystem::temp_directory_path() / "nvidia_ai_denoiser").string();
            }
            if (g_verbosity >= 2)
                PrintInfo("Temp output dir: %s", temp_dir.c_str());
        }
        else if (arg == "-bo" || arg == "--beauty-only")
        {
            beauty_only = true;
            if (g_verbosity >= 2)
                PrintInfo("Beauty-only output enabled");
        }
        else if (arg == "-m" || arg == "--mode")
        {
            const std::string mode_str(requireNextArg(i, arg));
            if (mode_str == "temporal")
            {
                force_spatial = false;
                no_aovs = false;
            }
            else if (mode_str == "spatial")
            {
                force_spatial = true;
                no_aovs = false;
            }
            else if (mode_str == "beauty")
            {
                force_spatial = true;
                no_aovs = true;
            }
            else
            {
                PrintError("Invalid mode '%s'. Expected: temporal, spatial, or beauty", mode_str.c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            if (g_verbosity >= 2)
                PrintInfo("Denoising mode: %s", mode_str.c_str());
        }
        else if (arg == "-h" || arg == "--help")
        {
            printParams();
        }
    }

    if (g_verbosity >= 2)
        PrintInfo("Using GPU %d: %s (compute %d.%d) with %dMB memory", selected_device_id, g_device_props[selected_device_id].name,
                                                                    g_device_props[selected_device_id].major, g_device_props[selected_device_id].minor,
                                                                    g_device_props[selected_device_id].totalGlobalMem / 1024 / 1024);

    // OptiX 9.1 requires Turing (compute 7.5 / RTX 2000) or newer
    const auto& dev_prop = g_device_props[selected_device_id];
    if (dev_prop.major * 10 + dev_prop.minor < 75)
    {
        PrintError("GPU %d (%s, compute %d.%d) is unsupported: OptiX 9.1 requires Turing (compute 7.5 / RTX 2000) or newer",
                   selected_device_id, dev_prop.name, dev_prop.major, dev_prop.minor);
        cleanup();
        exitfunc(EXIT_FAILURE);
    }

    const bool beauty_has_pattern = !beauty_pattern.empty() && hasFramePattern(beauty_pattern);
    if (beauty_has_pattern && (!has_start || !has_end))
    {
        const std::vector<int> discovered = discoverSequenceFrames(beauty_pattern);
        if (discovered.empty())
        {
            PrintError("No frames found matching sequence pattern: %s", beauty_pattern.c_str());
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
        if (!has_start) { frame_start = discovered.front(); has_start = true; }
        if (!has_end)   { frame_end   = discovered.back();  has_end   = true; }
        PrintInfo("Auto-detected frame range: %d-%d (%zu frame(s))", frame_start, frame_end, discovered.size());
    }
    if (has_start != has_end)
    {
        PrintError("Both -s and -e must be specified for sequence denoising");
        cleanup();
        exitfunc(EXIT_FAILURE);
    }
    const bool sequence_mode = has_start && has_end;
    if (sequence_mode && frame_end < frame_start)
    {
        PrintError("Sequence end frame (%d) must be >= start frame (%d)", frame_end, frame_start);
        cleanup();
        exitfunc(EXIT_FAILURE);
    }
    if (!sequence_mode)
        frame_start = frame_end = 0;

    // Load first frame (or single image)
    if (!beauty_pattern.empty())
    {
        const std::string first_beauty = sequence_mode ? expandFramePattern(beauty_pattern, frame_start) : beauty_pattern;
        if (!loadImageBuf(g_input_beauty, first_beauty, "Input image"))
        {
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
        b_loaded = true;
    }
    if (!albedo_pattern.empty())
    {
        const std::string first_albedo = sequence_mode ? expandFramePattern(albedo_pattern, frame_start) : albedo_pattern;
        if (!loadImageBuf(g_input_albedo, first_albedo, "Albedo image"))
        {
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
        a_loaded = true;
    }
    if (!normal_pattern.empty())
    {
        const std::string first_normal = sequence_mode ? expandFramePattern(normal_pattern, frame_start) : normal_pattern;
        if (!loadImageBuf(g_input_normal, first_normal, "Normal image"))
        {
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
        n_loaded = true;
    }
    if (!mv_pattern.empty())
    {
        const std::string first_mv = sequence_mode ? expandFramePattern(mv_pattern, frame_start) : mv_pattern;
        if (!loadImageBuf(g_input_motion_vectors, first_mv, "Motion vector image"))
        {
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
        mv_loaded = true;
    }

    // Check if a beauty has been loaded
    if (!b_loaded)
    {
        PrintError("No input image could be loaded");
        cleanup();
        exitfunc(EXIT_FAILURE);
    }

    // Resolve channels for beauty and optional guides (separate files, single-part multilayer, or multipart EXR)
    std::vector<std::unique_ptr<OIIO::ImageBuf>> beauty_parts;
    if (!loadSubimages(g_input_beauty.filename, beauty_parts))
    {
        cleanup();
        exitfunc(EXIT_FAILURE);
    }
    const bool beauty_is_multilayer = (beauty_parts.size() > 1) || (beauty_parts[0]->spec().nchannels > 4);
    const RendererDefaults rdef = detectRendererDefaults(beauty_parts[0]->spec());
    if (g_verbosity >= 2)
        PrintInfo("Detected renderer: %s", rdef.name);

    ChannelSelection beauty_sel = beauty_ch_sel.empty()
        ? resolveAnyInSubimages(beauty_parts, rdef.beauty, 4)
        : resolveInSubimages(beauty_parts, beauty_ch_sel, 4);
    if (!beauty_sel.valid() && beauty_ch_sel.empty())
        beauty_sel = {0, resolveDefaultBeautyChannels(beauty_parts[0]->spec(), 4)};
    if (!beauty_sel.valid())
    {
        PrintError("Failed to find beauty channels '%s' in %s", beauty_ch_sel.c_str(), g_input_beauty.filename.c_str());
        cleanup();
        exitfunc(EXIT_FAILURE);
    }
    std::vector<int>& beauty_channels = beauty_sel.channels;
    OIIO::ImageBuf* beauty_buf = beauty_parts[beauty_sel.subimage].get();
    if (g_verbosity >= 2)
        PrintInfo("Beauty channels (subimage %d): %s", beauty_sel.subimage,
                  formatChannelList(beauty_buf->spec(), beauty_channels).c_str());

    // Load companion guide files passed with -g / --guides (repeatable)
    struct GuideSource
    {
        FileSpec spec;
        std::string first_path;
        std::vector<std::unique_ptr<OIIO::ImageBuf>> parts;
        RendererDefaults rdef;
    };
    std::vector<GuideSource> guide_sources;
    guide_sources.reserve(guide_specs.size());
    for (const auto& gspec : guide_specs)
    {
        GuideSource gs;
        gs.spec = gspec;
        gs.first_path = sequence_mode ? expandFramePattern(gspec.path, frame_start) : gspec.path;
        if (!loadSubimages(gs.first_path, gs.parts))
        {
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
        gs.rdef = detectRendererDefaults(gs.parts[0]->spec());
        guide_sources.push_back(std::move(gs));
    }

    bool a_from_beauty = false, n_from_beauty = false, mv_from_beauty = false;
    int a_guide_idx = -1, n_guide_idx = -1, mv_guide_idx = -1;
    ChannelSelection albedo_sel, normal_sel, mv_sel;

    auto resolveSlot = [&](const char* label,
                           const std::string& input_explicit,
                           std::string FileSpec::* gspec_member,
                           std::vector<const char*> RendererDefaults::* rdef_member,
                           int max_ch,
                           bool allow_auto,
                           bool& out_loaded,
                           bool& out_from_beauty,
                           int& out_guide_idx,
                           std::string& out_pattern) -> ChannelSelection {
        // 1. Explicit override on any -g spec
        for (size_t idx = 0; idx < guide_sources.size(); ++idx)
        {
            const std::string& ov = guide_sources[idx].spec.*gspec_member;
            if (ov.empty()) continue;
            auto sel = resolveInSubimages(guide_sources[idx].parts, ov, max_ch);
            if (!sel.valid())
            {
                PrintError("Failed to find %s channels '%s' in %s", label, ov.c_str(), guide_sources[idx].first_path.c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            out_loaded = true;
            out_guide_idx = (int)idx;
            out_pattern = guide_sources[idx].spec.path;
            return sel;
        }
        // 2. Explicit override on -i spec
        if (!input_explicit.empty())
        {
            auto sel = resolveInSubimages(beauty_parts, input_explicit, max_ch);
            if (!sel.valid())
            {
                PrintError("Failed to find %s channels '%s' in %s", label, input_explicit.c_str(), g_input_beauty.filename.c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            out_loaded = out_from_beauty = true;
            return sel;
        }
        if (!allow_auto) return {};
        // 3. Auto-detect in -g files
        for (size_t idx = 0; idx < guide_sources.size(); ++idx)
        {
            auto sel = resolveAnyInSubimages(guide_sources[idx].parts, guide_sources[idx].rdef.*rdef_member, max_ch);
            if (!sel.valid()) sel = resolveAnyInSubimages(guide_sources[idx].parts, rdef.*rdef_member, max_ch);
            if (sel.valid())
            {
                out_loaded = true;
                out_guide_idx = (int)idx;
                out_pattern = guide_sources[idx].spec.path;
                return sel;
            }
        }
        // 4. Auto-detect in -i multilayer/multipart EXR
        if (beauty_is_multilayer)
        {
            auto sel = resolveAnyInSubimages(beauty_parts, rdef.*rdef_member, max_ch);
            if (sel.valid())
            {
                out_loaded = out_from_beauty = true;
                return sel;
            }
        }
        return {};
    };

    albedo_sel = resolveSlot("albedo", albedo_ch_sel, &FileSpec::albedo, &RendererDefaults::albedo, 4, !no_aovs, a_loaded, a_from_beauty, a_guide_idx, albedo_pattern);
    normal_sel = resolveSlot("normal", normal_ch_sel, &FileSpec::normal, &RendererDefaults::normal, 4, !no_aovs && a_loaded, n_loaded, n_from_beauty, n_guide_idx, normal_pattern);
    mv_sel     = resolveSlot("motion vector", mv_ch_sel, &FileSpec::motion, &RendererDefaults::motion, 2, !no_aovs && !force_spatial, mv_loaded, mv_from_beauty, mv_guide_idx, mv_pattern);

    std::vector<int>& albedo_channels = albedo_sel.channels;
    std::vector<int>& normal_channels = normal_sel.channels;
    std::vector<int>& mv_channels = mv_sel.channels;

    if (a_loaded && g_verbosity >= 2)
        PrintInfo("Albedo channels%s: %s", a_from_beauty ? " (from input)" : " (from -g)",
                  formatChannelList((a_from_beauty ? beauty_parts[albedo_sel.subimage] : guide_sources[a_guide_idx].parts[albedo_sel.subimage])->spec(), albedo_channels).c_str());
    if (n_loaded && g_verbosity >= 2)
        PrintInfo("Normal channels%s: %s", n_from_beauty ? " (from input)" : " (from -g)",
                  formatChannelList((n_from_beauty ? beauty_parts[normal_sel.subimage] : guide_sources[n_guide_idx].parts[normal_sel.subimage])->spec(), normal_channels).c_str());
    if (mv_loaded && g_verbosity >= 2)
        PrintInfo("Motion vector channels%s: %s", mv_from_beauty ? " (from input)" : " (from -g)",
                  formatChannelList((mv_from_beauty ? beauty_parts[mv_sel.subimage] : guide_sources[mv_guide_idx].parts[mv_sel.subimage])->spec(), mv_channels).c_str());

    // If a normal AOV is loaded then we also require an albedo AOV
    if (n_loaded && !a_loaded)
    {
        PrintError("You cannot use a normal AOV without an albedo");
        cleanup();
        exitfunc(EXIT_FAILURE);
    }

    // Treat -o as a folder if: existing directory, trailing slash, no extension,
    // or sequence mode where -o itself does not contain a frame pattern.
    bool output_is_dir = false;
    if (!output_pattern.empty())
    {
        const char back = output_pattern.back();
        const std::filesystem::path op(output_pattern);
        const bool seq_without_pattern = sequence_mode && !hasFramePattern(output_pattern);
        output_is_dir = std::filesystem::is_directory(op) || back == '/' || back == '\\' ||
                        !op.has_extension() || seq_without_pattern;
        if (output_is_dir)
        {
            const std::filesystem::path ip(g_input_beauty.filename);
            const std::filesystem::path in_dir = ip.has_parent_path() ? ip.parent_path() : std::filesystem::path(".");
            if (std::filesystem::weakly_canonical(op) == std::filesystem::weakly_canonical(in_dir))
            {
                PrintError("Output folder cannot be the same as input folder: %s", output_pattern.c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            std::filesystem::create_directories(op);
        }
    }

    if (use_temp_dir)
        std::filesystem::create_directories(temp_dir);

    // If no output path then we need an suffix for the new file
    if (g_input_beauty.output_filename.empty() && out_suffix.empty())
    {
        PrintError("No output suffix set");
        cleanup();
        exitfunc(EXIT_FAILURE);
    }


    OIIO::ImageBuf* albedo_buf = a_from_beauty ? beauty_parts[albedo_sel.subimage].get() : (a_loaded ? guide_sources[a_guide_idx].parts[albedo_sel.subimage].get() : nullptr);
    OIIO::ImageBuf* normal_buf = n_from_beauty ? beauty_parts[normal_sel.subimage].get() : (n_loaded ? guide_sources[n_guide_idx].parts[normal_sel.subimage].get() : nullptr);
    OIIO::ImageBuf* mv_buf     = mv_from_beauty ? beauty_parts[mv_sel.subimage].get() : (mv_loaded ? guide_sources[mv_guide_idx].parts[mv_sel.subimage].get() : nullptr);

    OIIO::ROI beauty_roi, albedo_roi, normal_roi, mv_roi;
    beauty_roi = OIIO::get_roi(beauty_buf->spec());
    int b_width = beauty_roi.width();
    int b_height = beauty_roi.height();
    if (a_loaded)
    {
        albedo_roi = OIIO::get_roi(albedo_buf->spec());
        if (n_loaded)
            normal_roi = OIIO::get_roi(normal_buf->spec());
    }

    // Check that our feature buffers are the same resolution as our beauty
    int a_width = (a_loaded) ? albedo_roi.width() : 0;
    int a_height = (a_loaded) ? albedo_roi.height() : 0;
    if (a_loaded)
    {
        if (a_width != b_width || a_height != b_height)
        {
            PrintError("Aldedo image not same resolution as beauty");
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
    }

    int n_width = (n_loaded) ? normal_roi.width() : 0;
    int n_height = (n_loaded) ? normal_roi.height() : 0;
    if (n_loaded)
    {
        if (n_width != b_width || n_height != b_height)
        {
            PrintError("Normal image not same resolution as beauty");
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
    }

    int mv_width = 0;
    int mv_height = 0;
    if (mv_loaded)
    {
        mv_roi = OIIO::get_roi(mv_buf->spec());
        mv_width = mv_roi.width();
        mv_height = mv_roi.height();
        if (mv_width != b_width || mv_height != b_height)
        {
            PrintError("Motion vector image not same resolution as beauty");
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
    }

    // Select the GPU we want to use
    CU_CHECK(cudaSetDevice(selected_device_id));

    // The runtime API lazily initializes its CUDA context on first usage
    // Calling cudaFree here forces our context to initialize
    // TODO: Time this?
    CU_CHECK(cudaFree(0));

    // Create a stream to run the denoiser on
    cudaStream_t cuda_stream;
    CU_CHECK(cudaStreamCreate(&cuda_stream));

    // Initialize our optix context
    CUcontext cuCtx = 0; // Zero means take the current context
    OptixDeviceContext optix_context = nullptr;
    result = optixDeviceContextCreate(cuCtx, nullptr, &optix_context);
    if (result != OPTIX_SUCCESS)
    {
        PrintError("Could not create OptiX context: (%d) %s", result, optixGetErrorName(result));
        cleanup();
        exitfunc(EXIT_FAILURE);
    }

    // Set the denoiser options
    OptixDenoiserOptions denoiser_options = {};
    denoiser_options.guideAlbedo = a_loaded;
    denoiser_options.guideNormal = n_loaded;

    // Iniitalize the OptiX denoiser
    const bool temporal_mode = !force_spatial && sequence_mode && frame_end > frame_start;
    OptixDenoiser optix_denoiser = nullptr;
    OptixDenoiserModelKind model = OPTIX_DENOISER_MODEL_KIND_AOV;
    if (temporal_mode)
        model = OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV;
    OPTIX_CHECK( optixDenoiserCreate(optix_context, model, &denoiser_options, &optix_denoiser) );
    // Compute memory needed for the denoiser to exist on the GPU
    OptixDenoiserSizes denoiser_sizes;
    memset(&denoiser_sizes, 0, sizeof(OptixDenoiserSizes));
    OPTIX_CHECK( optixDenoiserComputeMemoryResources(optix_denoiser, b_width, b_height, &denoiser_sizes) );
    // Allocate this space on the GPu
    void* denoiser_state_buffer = nullptr;
    void* denoiser_scratch_buffer = nullptr;
    CU_CHECK(cudaMalloc(&denoiser_state_buffer, denoiser_sizes.stateSizeInBytes));
    CU_CHECK(cudaMalloc(&denoiser_scratch_buffer, denoiser_sizes.withoutOverlapScratchSizeInBytes));
    // Setup the denoiser
    OPTIX_CHECK( optixDenoiserSetup(optix_denoiser, cuda_stream,
                                            b_width, b_height,
                                            (CUdeviceptr)denoiser_state_buffer,   denoiser_sizes.stateSizeInBytes,
                                            (CUdeviceptr)denoiser_scratch_buffer, denoiser_sizes.withoutOverlapScratchSizeInBytes) );

    // Set the denoiser parameters
    OptixDenoiserParams denoiser_params = {};
    // TODO: Expose option for this
#if OPTIX_VERSION >= 80000
    denoiser_options.denoiseAlpha = OptixDenoiserAlphaMode(0);
#elif OPTIX_VERSION >= 70600
    denoiser_params.denoiseAlpha = OptixDenoiserAlphaMode(0);
#else
    denoiser_params.denoiseAlpha = 0;
#endif
    denoiser_params.blendFactor = blend;

    // When motion vectors are given on the command line we assume this is not the first frame in a sequence.
    // For the first frame motion vectors are not given (initialized to zero in device memory).
    // The previous-denoised image for the first frame should be the first noisy image in a sequence.
    denoiser_params.temporalModeUsePreviousLayers = mv_loaded;

    // Create and set our OptiX layers
    std::vector<OptixDenoiserLayer> layers(1);
    memset (&layers[0], 0, sizeof(OptixDenoiserLayer) * layers.size());

    // Allocate memory for all our layers on the GPU
    for (auto& l : layers)
    {
        // Input
        CU_CHECK(cudaMalloc(((void**)&(l.input.data)), sizeof(float) * 4 * b_width * b_height));
        l.input.width              = b_width;
        l.input.height             = b_height;
        l.input.rowStrideInBytes   = b_width * sizeof(float) * 4;
        l.input.pixelStrideInBytes = sizeof(float) * 4;
        l.input.format             = OPTIX_PIXEL_FORMAT_FLOAT4;

        // Output
        CU_CHECK(cudaMalloc(((void**)&(l.output.data)), sizeof(float) * 4 * b_width * b_height));
        l.output.width              = b_width;
        l.output.height             = b_height;
        l.output.rowStrideInBytes   = b_width * sizeof(float) * 4;
        l.output.pixelStrideInBytes = sizeof(float) * 4;
        l.output.format             = OPTIX_PIXEL_FORMAT_FLOAT4;
    }

    // If we have a previous frame or are running a temporal sequence, allocate previousOutput buffer
    if (temporal_mode)
    {
        auto& l = layers[0];
        CU_CHECK(cudaMalloc(((void**)&l.previousOutput.data), sizeof(float) * 4 * b_width * b_height));
        l.previousOutput.width              = b_width;
        l.previousOutput.height             = b_height;
        l.previousOutput.rowStrideInBytes   = b_width * sizeof(float) * 4;
        l.previousOutput.pixelStrideInBytes = sizeof(float) * 4;
        l.previousOutput.format             = OPTIX_PIXEL_FORMAT_FLOAT4;
    }

    OptixDenoiserGuideLayer guide_layer = {};
    // albedo
    if (a_loaded)
    {
        CU_CHECK(cudaMalloc(((void**)&guide_layer.albedo.data), sizeof(float) * 4 * b_width * b_height));
        // guide_layer.albedo.data               = (CUdeviceptr)albedo_buffer;
        guide_layer.albedo.width              = a_width;
        guide_layer.albedo.height             = a_height;
        guide_layer.albedo.rowStrideInBytes   = a_width * sizeof(float) * 4;
        guide_layer.albedo.pixelStrideInBytes = sizeof(float) * 4;
        guide_layer.albedo.format             = OPTIX_PIXEL_FORMAT_FLOAT4;
    }

    // normal
    if (n_loaded)
    {
        CU_CHECK(cudaMalloc(((void**)&guide_layer.normal.data), sizeof(float) * 4 * b_width * b_height));
        // guide_layer.normal.data               = (CUdeviceptr)normal_buffer;
        guide_layer.normal.width              = n_width;
        guide_layer.normal.height             = n_height;
        guide_layer.normal.rowStrideInBytes   = n_width * sizeof(float) * 4;
        guide_layer.normal.pixelStrideInBytes = sizeof(float) * 4;
        guide_layer.normal.format             = OPTIX_PIXEL_FORMAT_FLOAT4;
    }

    // motion vectors
    // if not given on the command line, assume it is the first frame and set them to zero (no motion)
    // assume temporal mode if previous denoised image is given or running a sequence
    if (mv_loaded || temporal_mode)
    {
        CU_CHECK(cudaMalloc(((void**)&guide_layer.flow.data), sizeof(float) * 2 * b_width * b_height));
        guide_layer.flow.width              = b_width;
        guide_layer.flow.height             = b_height;
        guide_layer.flow.rowStrideInBytes   = b_width * sizeof(float) * 2;
        guide_layer.flow.pixelStrideInBytes = sizeof(float) * 2;
        guide_layer.flow.format             = OPTIX_PIXEL_FORMAT_FLOAT2;
        if (!mv_loaded)
            CU_CHECK(cudaMemset((void*)guide_layer.flow.data, 0, sizeof(float) * 2 * b_width * b_height));
    }

    // Set up denoiser-internal data for temporal denoising.
    if (temporal_mode)
    {
        size_t internal_size = b_width * b_height * denoiser_sizes.internalGuideLayerPixelSizeInBytes;

        guide_layer.previousOutputInternalGuideLayer.width  = b_width;
        guide_layer.previousOutputInternalGuideLayer.height = b_height;
        guide_layer.previousOutputInternalGuideLayer.pixelStrideInBytes = unsigned(denoiser_sizes.internalGuideLayerPixelSizeInBytes);
        guide_layer.previousOutputInternalGuideLayer.rowStrideInBytes = guide_layer.previousOutputInternalGuideLayer.width * guide_layer.previousOutputInternalGuideLayer.pixelStrideInBytes;
        guide_layer.previousOutputInternalGuideLayer.format = OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER;

        // Allocate device memory for internal guide layer data
        CU_CHECK(cudaMalloc(((void**)&guide_layer.previousOutputInternalGuideLayer.data), internal_size));

        // Clear for first frame use. Might be overwritten with saved internal data (-pid).
        CU_CHECK(cudaMemset((void*)guide_layer.previousOutputInternalGuideLayer.data, 0, internal_size));

        guide_layer.outputInternalGuideLayer = guide_layer.previousOutputInternalGuideLayer;
        CU_CHECK(cudaMalloc(((void**)&guide_layer.outputInternalGuideLayer.data), internal_size));
    }

    unsigned int buffer_size = 4 * b_width * b_height;
    std::vector<float> host_scratch(buffer_size, 0.f);
    const unsigned int mv_buffer_size = 2 * b_width * b_height;

    struct FrameData
    {
        int frame = 0;
        std::string beauty_filename;
        std::vector<std::unique_ptr<OIIO::ImageBuf>> beauty_parts;
        OIIO::ROI beauty_roi;
        std::vector<float> beauty_all;
        std::vector<float> beauty_f4;
        std::vector<float> albedo_f4;
        std::vector<float> normal_f4;
        std::vector<float> mv_f2;
        bool ok = false;
        std::string error;
    };

    auto packFromInterleaved = [](const std::vector<float>& src, int total_ch,
                                  const std::vector<int>& channels, uint8_t dst_ch, int w, int h) {
        const size_t npixels = static_cast<size_t>(w) * h;
        const size_t copy_ch = std::min<size_t>(channels.size(), dst_ch);
        std::vector<float> dst(npixels * dst_ch, 0.f);
        for (size_t i = 0; i < npixels; ++i)
            for (size_t c = 0; c < copy_ch; ++c)
                dst[i * dst_ch + c] = src[i * total_ch + channels[c]];
        return dst;
    };

    auto packToFloat = [&](const std::vector<float>& src, uint8_t src_ch, uint8_t dst_ch, int w, int h) {
        std::vector<float> dst(static_cast<size_t>(w) * h * dst_ch, 0.f);
        imageConvertFormat(const_cast<float*>(src.data()), src_ch, dst.data(), dst_ch, w, h);
        return dst;
    };

    auto loadFrame = [&](int frame, std::vector<std::unique_ptr<OIIO::ImageBuf>> existing_parts) -> FrameData {
        FrameData fd;
        fd.frame = frame;
        fd.beauty_filename = (frame == frame_start && !sequence_mode)
            ? g_input_beauty.filename
            : expandFramePattern(beauty_pattern, frame);

        if (!existing_parts.empty())
            fd.beauty_parts = std::move(existing_parts);
        else if (!loadSubimages(fd.beauty_filename, fd.beauty_parts))
        {
            fd.error = "Failed to load frame " + std::to_string(frame);
            return fd;
        }

        OIIO::ImageBuf* f_beauty_buf = fd.beauty_parts[beauty_sel.subimage].get();
        fd.beauty_roi = OIIO::get_roi(f_beauty_buf->spec());
        if (fd.beauty_roi.width() != b_width || fd.beauty_roi.height() != b_height)
        {
            fd.error = "Frame " + std::to_string(frame) + " resolution does not match first frame";
            return fd;
        }

        // Read the beauty subimage once; reuse for any guides stored in the same subimage (e.g. Arnold)
        const int b_total_ch = fd.beauty_roi.nchannels();
        fd.beauty_all.resize(static_cast<size_t>(b_width) * b_height * b_total_ch);
        if (!f_beauty_buf->get_pixels(fd.beauty_roi, OIIO::TypeDesc::FLOAT, fd.beauty_all.data()))
        {
            fd.error = "Failed to read pixels for frame " + std::to_string(frame);
            return fd;
        }
        fd.beauty_f4 = packFromInterleaved(fd.beauty_all, b_total_ch, beauty_channels, 4, b_width, b_height);

        // Read guide layers (reuse beauty_all if same subimage, else load from subimage or separate file)
        std::unique_ptr<OIIO::ImageBuf> tmp_a, tmp_n, tmp_mv;
        auto readGuide = [&](bool loaded, bool from_beauty, const std::string& pattern,
                             OIIO::ImageBuf* static_buf, std::unique_ptr<OIIO::ImageBuf>& tmp,
                             const ChannelSelection& sel, const OIIO::ROI& roi,
                             uint8_t dst_ch, int gw, int gh, std::vector<float>& out_f) {
            if (!loaded)
                return;
            if (from_beauty && sel.subimage == beauty_sel.subimage)
            {
                out_f = packFromInterleaved(fd.beauty_all, b_total_ch, sel.channels, dst_ch, gw, gh);
                return;
            }
            OIIO::ImageBuf* gbuf = nullptr;
            if (from_beauty)
                gbuf = fd.beauty_parts[sel.subimage].get();
            else if (frame != frame_start && hasFramePattern(pattern))
            {
                const std::string gpath = expandFramePattern(pattern, frame);
                tmp = std::make_unique<OIIO::ImageBuf>(gpath);
                if (!tmp->init_spec(gpath, sel.subimage, 0))
                {
                    fd.error = "Failed to load guide " + gpath;
                    return;
                }
                gbuf = tmp.get();
            }
            else
                gbuf = static_buf;
            std::vector<float> pix;
            if (!readChannels(*gbuf, roi, sel.channels, pix))
            {
                fd.error = "Failed to read guide pixels for frame " + std::to_string(frame);
                return;
            }
            out_f = packToFloat(pix, (uint8_t)sel.channels.size(), dst_ch, gw, gh);
        };

        readGuide(a_loaded, a_from_beauty, albedo_pattern, albedo_buf, tmp_a,
                  albedo_sel, albedo_roi, 4, a_width, a_height, fd.albedo_f4);
        if (!fd.error.empty()) return fd;
        readGuide(n_loaded, n_from_beauty, normal_pattern, normal_buf, tmp_n,
                  normal_sel, normal_roi, 4, n_width, n_height, fd.normal_f4);
        if (!fd.error.empty()) return fd;
        readGuide(mv_loaded, mv_from_beauty, mv_pattern, mv_buf, tmp_mv,
                  mv_sel, mv_roi, 2, mv_width, mv_height, fd.mv_f2);
        if (!fd.error.empty()) return fd;

        fd.ok = true;
        return fd;
    };

    auto computeOutPath = [&](int frame, const std::string& beauty_filename) {
        std::string out_path;
        if (output_is_dir)
            out_path = (std::filesystem::path(output_pattern) / std::filesystem::path(beauty_filename).filename()).string();
        else
            out_path = sequence_mode ? expandFramePattern(output_pattern, frame) : output_pattern;
        if (!out_suffix.empty())
        {
            if (out_path.empty())
                out_path = beauty_filename;
            size_t ext_loc = out_path.find_last_of('.');
            if (ext_loc != std::string::npos)
                out_path = out_path.substr(0, ext_loc) + out_suffix + out_path.substr(ext_loc);
            else
                out_path += out_suffix;
        }
        return out_path;
    };

    std::future<FrameData> next_future;
    std::future<void> write_future;
    const bool use_pipeline = sequence_mode;
    g_active_write_future = &write_future;
    g_join_next_future = [&]() {
        if (next_future.valid())
            (void)next_future.get();
    };

    FrameData cur_fd = loadFrame(frame_start, std::move(beauty_parts));
    if (!cur_fd.ok)
    {
        PrintError("%s", cur_fd.error.c_str());
        cleanup();
        exitfunc(EXIT_FAILURE);
    }

    for (int frame = frame_start; frame <= frame_end; ++frame)
    {
        const bool is_first_frame = (frame == frame_start);
        if (sequence_mode)
            PrintInfo("=== Frame %d (%d/%d) ===", frame, frame - frame_start + 1, frame_end - frame_start + 1);

        if (!is_first_frame)
        {
            cur_fd = use_pipeline ? next_future.get() : loadFrame(frame, {});
            if (!cur_fd.ok)
            {
                if (write_future.valid()) write_future.get();
                PrintError("%s", cur_fd.error.c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }

            // Ping-pong previous frame output and internal guide layers in GPU memory
            if (temporal_mode)
            {
                std::swap(layers[0].previousOutput.data, layers[0].output.data);
                std::swap(guide_layer.previousOutputInternalGuideLayer.data, guide_layer.outputInternalGuideLayer.data);
            }
        }

        // Kick off async prefetch for frame N+1 while frame N runs on the GPU
        if (use_pipeline && frame < frame_end)
            next_future = std::async(std::launch::async, loadFrame, frame + 1, std::vector<std::unique_ptr<OIIO::ImageBuf>>{});

        denoiser_params.temporalModeUsePreviousLayers = (!is_first_frame && temporal_mode) ? 1 : 0;

        // Upload beauty
        CU_CHECK(cudaMemcpy((void*)layers[0].input.data, cur_fd.beauty_f4.data(), sizeof(float) * buffer_size, cudaMemcpyHostToDevice));

        if (is_first_frame && temporal_mode)
            CU_CHECK(cudaMemcpy((void*)layers[0].previousOutput.data, (void*)layers[0].input.data, sizeof(float) * buffer_size, cudaMemcpyDeviceToDevice));

        if (a_loaded)
            CU_CHECK(cudaMemcpy((void*)guide_layer.albedo.data, cur_fd.albedo_f4.data(), sizeof(float) * buffer_size, cudaMemcpyHostToDevice));

        if (n_loaded)
            CU_CHECK(cudaMemcpy((void*)guide_layer.normal.data, cur_fd.normal_f4.data(), sizeof(float) * buffer_size, cudaMemcpyHostToDevice));

        if (mv_loaded)
            CU_CHECK(cudaMemcpy((void*)guide_layer.flow.data, cur_fd.mv_f2.data(), sizeof(float) * mv_buffer_size, cudaMemcpyHostToDevice));

        // Execute denoiser
        PrintInfo("Denoising...");
        clock_t start = clock();
        OPTIX_CHECK( optixDenoiserInvoke(optix_denoiser, cuda_stream, &denoiser_params,
                                            (CUdeviceptr)denoiser_state_buffer, denoiser_sizes.stateSizeInBytes,
                                            &guide_layer, &layers[0], (unsigned int)layers.size(), 0, 0,
                                            (CUdeviceptr)denoiser_scratch_buffer, denoiser_sizes.withoutOverlapScratchSizeInBytes) );
        int msec = (clock() - start) * 1000 / CLOCKS_PER_SEC;
        PrintInfo("Denoising complete in %d.%03d seconds", msec/1000, msec%1000);

        // Copy denoised beauty back to the CPU
        std::vector<float> beauty_out_f4(buffer_size);
        CU_CHECK(cudaMemcpy(beauty_out_f4.data(), (void*)layers[0].output.data, sizeof(float) * buffer_size, cudaMemcpyDeviceToHost));

        // Wait for previous async write (bounds RAM to 1 frame writing at a time)
        if (write_future.valid())
            write_future.get();

        const std::string final_out_path = computeOutPath(frame, cur_fd.beauty_filename);
        const std::string stage_out_path = use_temp_dir
            ? (std::filesystem::path(temp_dir) / std::filesystem::path(final_out_path).filename()).string()
            : final_out_path;
        auto writeTask = [final_out_path, stage_out_path, use_temp_dir,
                          parts = std::move(cur_fd.beauty_parts),
                          roi = cur_fd.beauty_roi, channels = beauty_channels,
                          all_pixels = std::move(cur_fd.beauty_all),
                          denoised_f4 = std::move(beauty_out_f4),
                          in_path = cur_fd.beauty_filename,
                          subidx = beauty_sel.subimage,
                          beauty_only]() mutable {
            const size_t npixels = static_cast<size_t>(roi.width()) * roi.height();
            const size_t nch = std::min<size_t>(channels.size(), 4);
            remove(stage_out_path.c_str());

            auto finalizeTemp = [&]() {
                if (!use_temp_dir)
                {
                    PrintInfo("Written out: %s", final_out_path.c_str());
                    return;
                }
                std::error_code ec;
                std::filesystem::rename(stage_out_path, final_out_path, ec);
                if (ec)
                {
                    ec.clear();
                    std::filesystem::copy_file(stage_out_path, final_out_path,
                                               std::filesystem::copy_options::overwrite_existing, ec);
                    std::filesystem::remove(stage_out_path);
                }
                if (ec)
                    PrintError("Could not move %s to %s: %s", stage_out_path.c_str(), final_out_path.c_str(), ec.message().c_str());
                else
                    PrintInfo("Written out: %s", final_out_path.c_str());
            };

            if (beauty_only)
            {
                auto out = OIIO::ImageOutput::create(stage_out_path);
                if (!out)
                {
                    PrintError("Could not create output writer for %s", stage_out_path.c_str());
                    return;
                }
                const OIIO::ImageSpec& in_spec = parts[subidx]->spec();
                OIIO::ImageSpec spec(roi.width(), roi.height(), (int)nch, in_spec.format);
                spec.default_channel_names();
                if (!in_spec.channelformats.empty())
                {
                    spec.channelformats.resize(nch);
                    for (size_t c = 0; c < nch; ++c)
                        spec.channelformats[c] = (channels[c] < (int)in_spec.channelformats.size())
                            ? in_spec.channelformats[channels[c]]
                            : in_spec.format;
                }
                const std::string comp = in_spec.get_string_attribute("compression");
                if (!comp.empty())
                    spec.attribute("compression", comp);

                bool ok = out->open(stage_out_path, spec);
                if (ok)
                {
                    if (nch == 4)
                        ok = out->write_image(OIIO::TypeDesc::FLOAT, denoised_f4.data());
                    else
                    {
                        std::vector<float> packed(npixels * nch);
                        for (size_t i = 0; i < npixels; ++i)
                            for (size_t c = 0; c < nch; ++c)
                                packed[i * nch + c] = denoised_f4[i * 4 + c];
                        ok = out->write_image(OIIO::TypeDesc::FLOAT, packed.data());
                    }
                }
                if (ok && out->close())
                    finalizeTemp();
                else
                    PrintError("Could not save file %s: %s", stage_out_path.c_str(), out->geterror().c_str());
                return;
            }

            // Patch denoised beauty directly into the original full-channel buffer
            const int total_ch = roi.nchannels();
            for (size_t i = 0; i < npixels; ++i)
                for (size_t c = 0; c < nch; ++c)
                    all_pixels[i * total_ch + channels[c]] = denoised_f4[i * 4 + c];

            if (writeMultipartImage(stage_out_path, parts, subidx, &all_pixels, in_path))
                finalizeTemp();
            else
                PrintError("Could not save file %s", stage_out_path.c_str());
        };

        if (use_pipeline)
            write_future = std::async(std::launch::async, std::move(writeTask));
        else
            writeTask();

    } // end frame loop

    if (write_future.valid())
        write_future.get();
    g_active_write_future = nullptr;
    g_join_next_future = nullptr;

    // Remove our gpu buffers
    for (auto& l : layers)
    {
        CU_CHECK(cudaFree((void*)l.input.data));
        CU_CHECK(cudaFree((void*)l.previousOutput.data));
        CU_CHECK(cudaFree((void*)l.output.data));
    }
    CU_CHECK(cudaFree((void*)guide_layer.albedo.data));
    CU_CHECK(cudaFree((void*)guide_layer.normal.data));
    CU_CHECK(cudaFree((void*)guide_layer.flow.data));
    CU_CHECK(cudaFree((void*)guide_layer.previousOutputInternalGuideLayer.data));
    CU_CHECK(cudaFree((void*)guide_layer.outputInternalGuideLayer.data));
    // Destroy the denoiser
    CU_CHECK(cudaFree(denoiser_state_buffer));
    CU_CHECK(cudaFree(denoiser_scratch_buffer));
    OPTIX_CHECK( optixDenoiserDestroy(optix_denoiser) );
    // Destroy the OptiX context
    OPTIX_CHECK( optixDeviceContextDestroy(optix_context) );
    // Delete our CUDA stream as well
    CU_CHECK(cudaStreamDestroy(cuda_stream));

    PrintInfo("Done!");
    cleanup();
    exitfunc(EXIT_SUCCESS);
}

