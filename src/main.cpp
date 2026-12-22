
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

#define DENOISER_MAJOR_VERSION 3
#define DENOISER_MINOR_VERSION 0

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
ImageInfo g_input_prev_denoised_frame;
ImageInfo g_input_albedo;
ImageInfo g_input_normal;
ImageInfo g_input_motion_vectors;
std::unordered_map<int, ImageInfo> g_input_aov;

// Previous frame denoiser-internal data, given on the command line. It is a binary file
// written by the denoiser (-oid).
std::stringstream prev_internal_data;
std::string prev_internal_data_filename;

// Output filename for denoiser-internal data (-oid).
std::string output_internal_data_filename;

// Logging verbosity level
int g_verbosity = 2;

// Application start time
std::chrono::high_resolution_clock::time_point g_app_start_time;

// Device count
std::vector<cudaDeviceProp> g_device_props;

void cleanup()
{
    if (g_input_beauty.data) delete g_input_beauty.data;
    if (g_input_albedo.data) delete g_input_albedo.data;
    if (g_input_normal.data) delete g_input_normal.data;
    if (g_input_motion_vectors.data) delete g_input_motion_vectors.data;
    for (auto& i: g_input_aov)
        if (i.second.data)
            delete i.second.data;
    prev_internal_data.str("");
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
    char buffer[256];
    sprintf(buffer, c, args...);
    std::cout<<getTime()<<"         | "<<buffer<<std::endl;
}

template<typename... Args>
void PrintWarning(const char *c, Args... args)
{
    char buffer[256];
    sprintf(buffer, c, args...);
    std::cerr<<getTime()<<" WARNING | "<<buffer<<std::endl;
}

template<typename... Args>
void PrintError(const char *c, Args... args)
{
    char buffer[256];
    sprintf(buffer, c, args...);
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
            const OIIO::ROI roi = OIIO::get_roi_full(spec);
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
            const OIIO::ROI roi = OIIO::get_roi_full(spec);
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

inline std::vector<float> readChannels(OIIO::ImageBuf& buf, const OIIO::ROI& roi, const std::vector<int>& channels)
{
    const size_t npixels = static_cast<size_t>(roi.width()) * roi.height();
    const int total_ch = roi.nchannels();
    std::vector<float> all(npixels * total_ch);
    buf.get_pixels(roi, OIIO::TypeDesc::FLOAT, all.data());

    if ((int)channels.size() == total_ch)
    {
        bool identity = true;
        for (int c = 0; c < total_ch; ++c)
            if (channels[c] != c) { identity = false; break; }
        if (identity)
            return all;
    }

    std::vector<float> out(npixels * channels.size());
    for (size_t i = 0; i < npixels; ++i)
        for (size_t c = 0; c < channels.size(); ++c)
            out[i * channels.size() + c] = all[i * total_ch + channels[c]];
    return out;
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

void printParams()
{
    // Always print parameters if needed
    int old_verbosity = g_verbosity;
    g_verbosity = 1;
    PrintInfo("Command line parameters");
    PrintInfo("-v [int]         : log verbosity level 0:disabled 1:simple 2:full (default 2)");
    PrintInfo("-i [string]      : path to input image or sequence (# / %%0Xd, supports multilayer EXR)");
    PrintInfo("-s [int]         : start frame for sequence denoising (optional; auto-detected from -i pattern)");
    PrintInfo("-e [int]         : end frame for sequence denoising (optional; auto-detected from -i pattern)");
    PrintInfo("-ich [string]    : beauty layer or comma-separated channels in input EXR (default: R,G,B[,A])");
    PrintInfo("-pi [string]     : path previous denoised result (optional, required for temporal denoising)");
    PrintInfo("-pich [string]   : previous denoised layer or channels (default: R,G,B[,A] in -pi)");
    PrintInfo("-aov%d [string]  : path to additional input AOV image to denoise");
    PrintInfo("-oaov%d [string] : path to additional AOV output image to denoise");
    PrintInfo("-o [string]      : path to output image or folder (reuses input filename when folder)");
    PrintInfo("-os [string]     : output suffix appended to input filename to create output image filename");
    PrintInfo("-a [string]      : path to input albedo AOV (optional)");
    PrintInfo("-ach [string]    : albedo layer/subimage or channels (default: per-renderer, e.g. Arnold denoise_albedo/albedo, Blender Denoising Albedo)");
    PrintInfo("-n [string]      : path to input normal AOV (optional, requires albedo AOV)");
    PrintInfo("-nch [string]    : normal layer/subimage or channels (default: per-renderer, e.g. Arnold N, Blender Denoising Normal)");
    PrintInfo("-mv [string]     : path to motion vector AOV (optional, required for temporal denoising)");
    PrintInfo("-mvch [string]   : motion vector layer/subimage or channels (default: per-renderer, e.g. Arnold motionvector, Blender Vector)");
    PrintInfo("-g/--guides [str]: companion guide EXR(s) to search for albedo/normal/motion (repeatable)");
    PrintInfo("-t/--temp-dir [p]: write EXRs to local temp dir first, then move/copy to -o (path optional; defaults to OS temp)");
    PrintInfo("-pid [string]    : path to prevoius denoiser-internal per-frame data (optional, required for temporal denoising)");
    PrintInfo("-oid [string]    : path to current denoiser-internal per-frame data (optional, required for temporal denoising)");
    PrintInfo("-b [float]       : blend amount (default 0)");
    PrintInfo("-hdr [int]       : Use HDR training data (default 1)");
    PrintInfo("-gpu [int]       : Select which GPU to use for denoising (default 0)");
    PrintInfo("-repeat [int]    : Execute the denoiser N times. Useful for profiling.");
    PrintInfo("-bo/--beauty-only: Output only the denoised beauty layer (R,G,B[,A])");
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
            }
            g_verbosity = std::stoi(std::string ( argv[i] ));
            break;
        }
    }
    PrintInfo("Launching Nvidia AI Denoiser command line app v%d.%d", DENOISER_MAJOR_VERSION, DENOISER_MINOR_VERSION);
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

    bool b_loaded, n_loaded, a_loaded, mv_loaded, pi_loaded, pid_loaded;
    b_loaded = n_loaded = a_loaded = mv_loaded = pi_loaded = pid_loaded = false;

    // Pass our command line args
    std::string out_suffix;
    std::string beauty_ch_sel, albedo_ch_sel, normal_ch_sel, mv_ch_sel, pi_ch_sel;
    std::string beauty_pattern, albedo_pattern, normal_pattern, mv_pattern, output_pattern;
    std::vector<std::string> guide_patterns;
    std::string temp_dir;
    bool use_temp_dir = false;
    int frame_start = 0, frame_end = 0;
    bool has_start = false, has_end = false;
    float blend = 0.f;
    unsigned int hdr = 1;
    unsigned int selected_device_id = 0;
    unsigned int num_runs = 1;
    bool denoise_aovs = false;
    bool beauty_only = false;
    if (argc == 1)
    {
        printParams();
        exitfunc(EXIT_SUCCESS);
    }
    for (int i=1; i<argc; i++)
    {
        const std::string arg( argv[i] );
        if (arg == "-i")
        {
            i++;
            beauty_pattern = std::string( argv[i] );
        }
        else if (arg == "-s")
        {
            i++;
            frame_start = std::stoi(std::string( argv[i] ));
            has_start = true;
        }
        else if (arg == "-e")
        {
            i++;
            frame_end = std::stoi(std::string( argv[i] ));
            has_end = true;
        }
        else if (arg == "-pi")
        {
            i++;
            g_input_prev_denoised_frame.filename = std::string( argv[i] );
            if (g_verbosity >= 2)
                PrintInfo("Previous denoised frame: %s", g_input_prev_denoised_frame.filename.c_str());
            g_input_prev_denoised_frame.data = new OIIO::ImageBuf(g_input_prev_denoised_frame.filename);
            if (g_input_prev_denoised_frame.data->init_spec(g_input_prev_denoised_frame.filename, 0, 0))
            {
                if (g_verbosity >= 2)
                    PrintInfo("Loaded successfully");
                pi_loaded = true;
            }
            else
            {
                PrintError("Failed to load previous denoised frame");
                PrintError("[OIIO]: %s", g_input_motion_vectors.data->geterror().c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
        }
        else if (arg == "-pid")
        {
            i++;
            prev_internal_data_filename = std::string(argv[i]);
            if (g_verbosity >= 2)
                PrintInfo("Previous denoiser-internal data: %s", prev_internal_data_filename.c_str());
            std::ifstream file(prev_internal_data_filename.c_str(), std::ios::binary);
            if (file.good())
            {
                prev_internal_data << file.rdbuf();
                pid_loaded = true;
            }
            else
            {
                PrintError("Failed to load previous denoiser-internal data");
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
        }
        else if (arg == "-oid")
        {
            i++;
            output_internal_data_filename = std::string(argv[i]);
            if (g_verbosity >= 2)
                PrintInfo("Current frame denoiser-internal data: %s", output_internal_data_filename.c_str());
        }
        else if (arg.find("-aov") != std::string::npos)
        {
            if (arg.size() == 4)
            {
                PrintError("-aov parameter requires number id such as -aov0");
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            int aov_id = std::stoi(arg.substr(4, arg.size()));
            i++;
            ImageInfo info;
            info.filename = std::string( argv[i] );
            if (g_verbosity >= 2)
                PrintInfo("Additional AOV %d input: %s", aov_id, info.filename.c_str());
            info.data = new OIIO::ImageBuf(info.filename);
            if (info.data->init_spec(info.filename, 0, 0))
            {
                if (g_verbosity >= 2)
                    PrintInfo("Loaded successfully");
                b_loaded = true;
                auto it = g_input_aov.find(aov_id);
                if (it == g_input_aov.end())
                {
                    g_input_aov[aov_id] = info;
                }
                else
                {
                    it->second.filename = info.filename;
                    if (it->second.data)
                        delete it->second.data;
                    it->second.data = info.data;
                }
                denoise_aovs = true;
            }
            else
            {
                PrintError("Failed to AOV input image");
                PrintError("[OIIO]: %s", info.data->geterror().c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
        }
        else if (arg.find("-oaov") != std::string::npos)
        {
            if (arg.size() == 5)
            {
                PrintError("-oaov parameter requires number id such as -oaov0");
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            int aov_id = std::stoi(arg.substr(5, arg.size()));

            i++;
            ImageInfo info;
            info.output_filename = std::string( argv[i] );
            if (g_verbosity >= 2)
                PrintInfo("Additional AOV %d output: %s", aov_id, info.output_filename.c_str());

            auto it = g_input_aov.find(aov_id);
            if (it == g_input_aov.end())
            {
                g_input_aov[aov_id] = info;
            }
            else
            {
                it->second.output_filename = info.output_filename;
            }
        }
        else if (arg == "-n")
        {
            i++;
            normal_pattern = std::string( argv[i] );
        }
        else if (arg == "-a")
        {
            i++;
            albedo_pattern = std::string( argv[i] );
        }
        else if (arg == "-mv")
        {
            i++;
            mv_pattern = std::string( argv[i] );
        }
        else if(arg == "-o")
        {
            i++;
            output_pattern = std::string( argv[i] );
            g_input_beauty.output_filename = output_pattern;
            if (g_verbosity >= 2)
                PrintInfo("Output image: %s", g_input_beauty.output_filename.c_str());
        }
        else if(arg == "-os")
        {
            i++;
            out_suffix = std::string( argv[i] );
            if (g_verbosity >= 2)
                PrintInfo("Output suffix: %s", out_suffix.c_str());
        }
        else if (arg == "-b")
        {
            i++;
            std::string blend_string( argv[i] );
            blend = std::stof(blend_string);
            if (g_verbosity >= 2)
                PrintInfo("Blend amount: %f", blend);
        }
        else if (arg == "-hdr")
        {
            i++;
            std::string hdr_string( argv[i] );
            hdr = std::stoi(hdr_string);
            if (g_verbosity >= 2)
                PrintInfo((hdr) ? "HDR training data enabled" : "HDR training data disabled");
        }
        else if (arg == "-gpu")
        {
            i++;
            std::string gpu_string( argv[i] );
            int gpu = std::stoi(gpu_string);
            if (gpu < 0 || gpu >= (int)g_device_props.size())
            {
                PrintError("GPU ID %d does not match any known GPU", gpu);
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            selected_device_id = (unsigned int)gpu;
        }
        else if (arg == "-repeat")
        {
            i++;
            std::string repeat_string( argv[i] );
            num_runs = std::max(std::stoi(repeat_string), 1);
            if (g_verbosity >= 2)
                PrintInfo("Number of repeats set to %d", num_runs);
        }
        else if (arg == "-ich")
        {
            i++;
            beauty_ch_sel = std::string( argv[i] );
        }
        else if (arg == "-ach")
        {
            i++;
            albedo_ch_sel = std::string( argv[i] );
        }
        else if (arg == "-nch")
        {
            i++;
            normal_ch_sel = std::string( argv[i] );
        }
        else if (arg == "-mvch")
        {
            i++;
            mv_ch_sel = std::string( argv[i] );
        }
        else if (arg == "-pich")
        {
            i++;
            pi_ch_sel = std::string( argv[i] );
        }
        else if (arg == "-g" || arg == "--guides")
        {
            i++;
            guide_patterns.push_back(std::string( argv[i] ));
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
        std::string pattern;
        std::string first_path;
        std::vector<std::unique_ptr<OIIO::ImageBuf>> parts;
        RendererDefaults rdef;
    };
    std::vector<GuideSource> guide_sources;
    guide_sources.reserve(guide_patterns.size());
    for (const auto& gp : guide_patterns)
    {
        GuideSource gs;
        gs.pattern = gp;
        gs.first_path = sequence_mode ? expandFramePattern(gp, frame_start) : gp;
        if (!loadSubimages(gs.first_path, gs.parts))
        {
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
        gs.rdef = detectRendererDefaults(gs.parts[0]->spec());
        guide_sources.push_back(std::move(gs));
    }

    auto findInGuideSources = [&](const std::string& explicit_sel,
                                  const std::vector<const char*>& fallback_defaults,
                                  std::vector<const char*> RendererDefaults::* member,
                                  int max_ch,
                                  int& out_source_idx) -> ChannelSelection {
        out_source_idx = -1;
        for (size_t idx = 0; idx < guide_sources.size(); ++idx)
        {
            const auto& gs = guide_sources[idx];
            ChannelSelection sel = explicit_sel.empty()
                ? resolveAnyInSubimages(gs.parts, gs.rdef.*member, max_ch)
                : resolveInSubimages(gs.parts, explicit_sel, max_ch);
            if (!sel.valid() && explicit_sel.empty())
                sel = resolveAnyInSubimages(gs.parts, fallback_defaults, max_ch);
            if (sel.valid())
            {
                out_source_idx = (int)idx;
                return sel;
            }
        }
        return {};
    };

    bool a_from_beauty = false, n_from_beauty = false, mv_from_beauty = false, pi_from_beauty = false;
    int a_guide_idx = -1, n_guide_idx = -1, mv_guide_idx = -1;
    ChannelSelection albedo_sel, normal_sel, mv_sel, pi_sel;
    std::vector<std::unique_ptr<OIIO::ImageBuf>> albedo_parts, normal_parts, mv_parts;

    auto resolveGuideFile = [&](const std::string& path,
                                std::vector<std::unique_ptr<OIIO::ImageBuf>>& parts,
                                const std::string& explicit_sel,
                                const std::vector<const char*>& defaults,
                                int max_ch, const char* label) -> ChannelSelection {
        if (!loadSubimages(path, parts))
        {
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
        const RendererDefaults gdef = detectRendererDefaults(parts[0]->spec());
        const bool is_multi = (parts.size() > 1) || (parts[0]->spec().nchannels > 4);
        ChannelSelection sel;
        if (!explicit_sel.empty())
            sel = resolveInSubimages(parts, explicit_sel, max_ch);
        else if (is_multi)
        {
            sel = resolveAnyInSubimages(parts, defaults, max_ch);
            if (!sel.valid())
                sel = resolveAnyInSubimages(parts, gdef.beauty, max_ch);
        }
        if (!sel.valid() && explicit_sel.empty())
            sel = {0, resolveDefaultBeautyChannels(parts[0]->spec(), max_ch)};
        if (!sel.valid())
        {
            PrintError("Failed to find %s channels '%s' in %s", label, explicit_sel.c_str(), path.c_str());
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
        return sel;
    };

    if (a_loaded)
    {
        albedo_sel = resolveGuideFile(g_input_albedo.filename, albedo_parts, albedo_ch_sel, rdef.albedo, 4, "albedo");
    }
    else
    {
        if (!guide_sources.empty())
        {
            albedo_sel = findInGuideSources(albedo_ch_sel, rdef.albedo, &RendererDefaults::albedo, 4, a_guide_idx);
            if (albedo_sel.valid())
            {
                a_loaded = true;
                albedo_pattern = guide_sources[a_guide_idx].pattern;
            }
        }
        if (!a_loaded && !albedo_ch_sel.empty())
        {
            albedo_sel = resolveInSubimages(beauty_parts, albedo_ch_sel, 4);
            if (!albedo_sel.valid())
            {
                PrintError("Failed to find albedo channels '%s' in %s", albedo_ch_sel.c_str(), g_input_beauty.filename.c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            a_loaded = a_from_beauty = true;
        }
        else if (!a_loaded && beauty_is_multilayer)
        {
            albedo_sel = resolveAnyInSubimages(beauty_parts, rdef.albedo, 4);
            if (albedo_sel.valid())
                a_loaded = a_from_beauty = true;
        }
    }
    std::vector<int>& albedo_channels = albedo_sel.channels;
    if (a_loaded && g_verbosity >= 2)
    {
        const auto& aspec = a_from_beauty ? beauty_parts[albedo_sel.subimage]->spec()
            : (a_guide_idx >= 0 ? guide_sources[a_guide_idx].parts[albedo_sel.subimage]->spec()
                                : albedo_parts[albedo_sel.subimage]->spec());
        PrintInfo("Albedo channels%s: %s", a_from_beauty ? " (from input)" : (a_guide_idx >= 0 ? " (from -g)" : ""),
                  formatChannelList(aspec, albedo_channels).c_str());
    }

    if (n_loaded)
    {
        normal_sel = resolveGuideFile(g_input_normal.filename, normal_parts, normal_ch_sel, rdef.normal, 4, "normal");
    }
    else
    {
        if (!guide_sources.empty())
        {
            normal_sel = findInGuideSources(normal_ch_sel, rdef.normal, &RendererDefaults::normal, 4, n_guide_idx);
            if (normal_sel.valid())
            {
                n_loaded = true;
                normal_pattern = guide_sources[n_guide_idx].pattern;
            }
        }
        if (!n_loaded && !normal_ch_sel.empty())
        {
            normal_sel = resolveInSubimages(beauty_parts, normal_ch_sel, 4);
            if (!normal_sel.valid())
            {
                PrintError("Failed to find normal channels '%s' in %s", normal_ch_sel.c_str(), g_input_beauty.filename.c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            n_loaded = n_from_beauty = true;
        }
        else if (!n_loaded && beauty_is_multilayer && a_loaded)
        {
            normal_sel = resolveAnyInSubimages(beauty_parts, rdef.normal, 4);
            if (normal_sel.valid())
                n_loaded = n_from_beauty = true;
        }
    }
    std::vector<int>& normal_channels = normal_sel.channels;
    if (n_loaded && g_verbosity >= 2)
    {
        const auto& nspec = n_from_beauty ? beauty_parts[normal_sel.subimage]->spec()
            : (n_guide_idx >= 0 ? guide_sources[n_guide_idx].parts[normal_sel.subimage]->spec()
                                : normal_parts[normal_sel.subimage]->spec());
        PrintInfo("Normal channels%s: %s", n_from_beauty ? " (from input)" : (n_guide_idx >= 0 ? " (from -g)" : ""),
                  formatChannelList(nspec, normal_channels).c_str());
    }

    if (mv_loaded)
    {
        mv_sel = resolveGuideFile(g_input_motion_vectors.filename, mv_parts, mv_ch_sel, rdef.motion, 2, "motion vector");
    }
    else
    {
        if (!guide_sources.empty())
        {
            mv_sel = findInGuideSources(mv_ch_sel, rdef.motion, &RendererDefaults::motion, 2, mv_guide_idx);
            if (mv_sel.valid())
            {
                mv_loaded = true;
                mv_pattern = guide_sources[mv_guide_idx].pattern;
            }
        }
        if (!mv_loaded && !mv_ch_sel.empty())
        {
            mv_sel = resolveInSubimages(beauty_parts, mv_ch_sel, 2);
            if (!mv_sel.valid())
            {
                PrintError("Failed to find motion vector channels '%s' in %s", mv_ch_sel.c_str(), g_input_beauty.filename.c_str());
                cleanup();
                exitfunc(EXIT_FAILURE);
            }
            mv_loaded = mv_from_beauty = true;
        }
        else if (!mv_loaded && beauty_is_multilayer)
        {
            mv_sel = resolveAnyInSubimages(beauty_parts, rdef.motion, 2);
            if (mv_sel.valid())
                mv_loaded = mv_from_beauty = true;
        }
    }
    std::vector<int>& mv_channels = mv_sel.channels;
    if (mv_loaded && g_verbosity >= 2)
    {
        const auto& mspec = mv_from_beauty ? beauty_parts[mv_sel.subimage]->spec()
            : (mv_guide_idx >= 0 ? guide_sources[mv_guide_idx].parts[mv_sel.subimage]->spec()
                                 : mv_parts[mv_sel.subimage]->spec());
        PrintInfo("Motion vector channels%s: %s", mv_from_beauty ? " (from input)" : (mv_guide_idx >= 0 ? " (from -g)" : ""),
                  formatChannelList(mspec, mv_channels).c_str());
    }

    if (pi_loaded)
    {
        pi_sel = {0, pi_ch_sel.empty()
            ? resolveDefaultBeautyChannels(g_input_prev_denoised_frame.data->spec(), 4)
            : resolveChannels(g_input_prev_denoised_frame.data->spec(), pi_ch_sel, 4)};
        if (!pi_sel.valid())
        {
            PrintError("Failed to find previous frame channels '%s' in %s", pi_ch_sel.c_str(), g_input_prev_denoised_frame.filename.c_str());
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
    }
    else if (!pi_ch_sel.empty())
    {
        pi_sel = resolveInSubimages(beauty_parts, pi_ch_sel, 4);
        if (!pi_sel.valid())
        {
            PrintError("Failed to find previous frame channels '%s' in %s", pi_ch_sel.c_str(), g_input_beauty.filename.c_str());
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
        pi_loaded = pi_from_beauty = true;
    }
    std::vector<int>& pi_channels = pi_sel.channels;
    if (pi_loaded && g_verbosity >= 2)
        PrintInfo("Previous frame channels%s: %s", pi_from_beauty ? " (from input)" : "",
                  formatChannelList((pi_from_beauty ? beauty_parts[pi_sel.subimage].get() : g_input_prev_denoised_frame.data)->spec(), pi_channels).c_str());

    // If a normal AOV is loaded then we also require an albedo AOV
    if (n_loaded && !a_loaded)
    {
        PrintError("You cannot use a normal AOV without an albedo");
        cleanup();
        exitfunc(EXIT_FAILURE);
    }

    // Treat -o as a folder if it is an existing directory, ends with a slash, or has no extension
    bool output_is_dir = false;
    if (!output_pattern.empty())
    {
        const char back = output_pattern.back();
        const std::filesystem::path op(output_pattern);
        output_is_dir = std::filesystem::is_directory(op) || back == '/' || back == '\\' || !op.has_extension();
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


    OIIO::ImageBuf* albedo_buf = a_from_beauty ? beauty_parts[albedo_sel.subimage].get()
        : (a_guide_idx >= 0 ? guide_sources[a_guide_idx].parts[albedo_sel.subimage].get()
                            : (a_loaded ? albedo_parts[albedo_sel.subimage].get() : nullptr));
    OIIO::ImageBuf* normal_buf = n_from_beauty ? beauty_parts[normal_sel.subimage].get()
        : (n_guide_idx >= 0 ? guide_sources[n_guide_idx].parts[normal_sel.subimage].get()
                            : (n_loaded ? normal_parts[normal_sel.subimage].get() : nullptr));
    OIIO::ImageBuf* mv_buf     = mv_from_beauty ? beauty_parts[mv_sel.subimage].get()
        : (mv_guide_idx >= 0 ? guide_sources[mv_guide_idx].parts[mv_sel.subimage].get()
                             : (mv_loaded ? mv_parts[mv_sel.subimage].get() : nullptr));
    OIIO::ImageBuf* pi_buf     = pi_from_beauty ? beauty_parts[pi_sel.subimage].get() : g_input_prev_denoised_frame.data;

    OIIO::ROI beauty_roi, albedo_roi, normal_roi, mv_roi, pi_roi;
    beauty_roi = OIIO::get_roi_full(beauty_buf->spec());
    int b_width = beauty_roi.width();
    int b_height = beauty_roi.height();
    if (a_loaded)
    {
        albedo_roi = OIIO::get_roi_full(albedo_buf->spec());
        if (n_loaded)
            normal_roi = OIIO::get_roi_full(normal_buf->spec());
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
        mv_roi = OIIO::get_roi_full(mv_buf->spec());
        mv_width = mv_roi.width();
        mv_height = mv_roi.height();
        if (mv_width != b_width || mv_height != b_height)
        {
            PrintError("Motion vector image not same resolution as beauty");
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
    }

    int pi_width = 0;
    int pi_height = 0;
    if (pi_loaded)
    {
        pi_roi = OIIO::get_roi_full(pi_buf->spec());
        pi_width = pi_roi.width();
        pi_height = pi_roi.height();
        if (pi_width != b_width || pi_height != b_height)
        {
            PrintError("Previous denoised frame not same resolution as beauty");
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
    }

    for (auto& it : g_input_aov)
    {
        auto& a = it.second;
        OIIO::ROI aov_roi = OIIO::get_roi_full(a.data->spec());
        if (aov_roi.width() != b_width || aov_roi.height() != b_height)
        {
            PrintError("AOV image %s not same resolution as beauty", a.filename.c_str());
            cleanup();
            exitfunc(EXIT_FAILURE);
        }
    }

    // Allocate space for our pixel data
    std::vector<float> beauty_pixels(static_cast<size_t>(b_width) * b_height * beauty_channels.size());
    std::vector<std::vector<float> > aov_pixels(g_input_aov.size());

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
    const bool temporal_mode = pi_loaded || (sequence_mode && frame_end > frame_start);
    OptixDenoiser optix_denoiser = nullptr;
    OptixDenoiserModelKind model = (hdr) ? OPTIX_DENOISER_MODEL_KIND_HDR : OPTIX_DENOISER_MODEL_KIND_LDR;
    // TODO: supprt temporal AOV denoising
    if (denoise_aovs && temporal_mode)
    {
        PrintError("Temporal AOV denoising not yet supported");
        cleanup();
        exitfunc(EXIT_FAILURE);
    }
    if (denoise_aovs)
        model = OPTIX_DENOISER_MODEL_KIND_AOV;

    // If denoiser-internal data are read/written or sequence mode is active, select kernel-prediction temporal mode.
    if (temporal_mode)
        model = (sequence_mode || pid_loaded || !output_internal_data_filename.empty()) ? OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV : OPTIX_DENOISER_MODEL_KIND_TEMPORAL;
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
    std::vector<OptixDenoiserLayer> layers(1 + g_input_aov.size());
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
        fd.beauty_roi = OIIO::get_roi_full(f_beauty_buf->spec());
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
            std::vector<float> pix = readChannels(*gbuf, roi, sel.channels);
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
    const bool use_pipeline = sequence_mode && !denoise_aovs;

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

        denoiser_params.temporalModeUsePreviousLayers = is_first_frame
            ? ((pi_loaded && mv_loaded) ? 1 : 0)
            : (temporal_mode ? 1 : 0);

        // Upload beauty
        CU_CHECK(cudaMemcpy((void*)layers[0].input.data, cur_fd.beauty_f4.data(), sizeof(float) * buffer_size, cudaMemcpyHostToDevice));

        if (is_first_frame)
        {
            // Copy our previous denoised frame data to the GPU (or seed from noisy input in sequence mode)
            if (pi_loaded)
            {
                std::vector<float> pi_pixels = readChannels(*pi_buf, pi_roi, pi_channels);
                memset(&host_scratch[0], 0, sizeof(float) * buffer_size);
                imageConvertFormat(&pi_pixels[0], (uint8_t)pi_channels.size(), &host_scratch[0], 4, b_width, b_height);
                CU_CHECK(cudaMemcpy((void*)layers[0].previousOutput.data, &host_scratch[0], sizeof(float) * buffer_size, cudaMemcpyHostToDevice));
            }
            else if (temporal_mode)
            {
                CU_CHECK(cudaMemcpy((void*)layers[0].previousOutput.data, (void*)layers[0].input.data, sizeof(float) * buffer_size, cudaMemcpyDeviceToDevice));
            }

            // Copy previous denoiser-internal data to the GPU
            if (pid_loaded)
            {
                size_t internal_size = b_width * b_height * denoiser_sizes.internalGuideLayerPixelSizeInBytes;
                CU_CHECK(cudaMemcpy((void*)guide_layer.previousOutputInternalGuideLayer.data, (void*)prev_internal_data.str().c_str(), internal_size, cudaMemcpyHostToDevice));
            }
        }

        if (a_loaded)
            CU_CHECK(cudaMemcpy((void*)guide_layer.albedo.data, cur_fd.albedo_f4.data(), sizeof(float) * buffer_size, cudaMemcpyHostToDevice));

        if (n_loaded)
            CU_CHECK(cudaMemcpy((void*)guide_layer.normal.data, cur_fd.normal_f4.data(), sizeof(float) * buffer_size, cudaMemcpyHostToDevice));

        if (mv_loaded)
            CU_CHECK(cudaMemcpy((void*)guide_layer.flow.data, cur_fd.mv_f2.data(), sizeof(float) * mv_buffer_size, cudaMemcpyHostToDevice));

        // Any additional AOVs that need to be denoised
        int aov = 1;
        for (auto& it : g_input_aov)
        {
            auto& a = it.second;
            OIIO::ROI aov_roi = OIIO::get_roi_full(a.data->spec());
            aov_pixels[aov - 1] = std::vector<float>(albedo_roi.width() * albedo_roi.height() * aov_roi.nchannels());
            a.data->get_pixels(aov_roi, OIIO::TypeDesc::FLOAT, &aov_pixels[aov - 1][0]);
            memset(&host_scratch[0], 0, sizeof(float) * buffer_size);
            imageConvertFormat(&aov_pixels[aov - 1][0], aov_roi.nchannels(), &host_scratch[0], 4, albedo_roi.width(), albedo_roi.height());
            CU_CHECK(cudaMemcpy((void*)layers[aov].input.data, &host_scratch[0], sizeof(float) * buffer_size, cudaMemcpyHostToDevice));
            aov++;
        }

        // Execute denoiser
        int sum = 0;
        for (unsigned int i = 0; i < num_runs; i++)
        {
            PrintInfo("Denoising...");
            clock_t start = clock(), diff;

            OPTIX_CHECK( optixDenoiserInvoke(optix_denoiser, cuda_stream, &denoiser_params,
                                                (CUdeviceptr)denoiser_state_buffer, denoiser_sizes.stateSizeInBytes,
                                                &guide_layer, &layers[0], (unsigned int)layers.size(), 0, 0,
                                                (CUdeviceptr)denoiser_scratch_buffer, denoiser_sizes.withoutOverlapScratchSizeInBytes) );
            diff = clock() - start;
            int msec = diff * 1000 / CLOCKS_PER_SEC;
            if (num_runs > 1)
                PrintInfo("Denoising run %d complete in %d.%03d seconds", i, msec/1000, msec%1000);
            else
                PrintInfo("Denoising complete in %d.%03d seconds", msec/1000, msec%1000);
            sum += msec;
        }
        if (num_runs > 1)
        {
            sum /= num_runs;
            PrintInfo("Denoising avg of %d complete in %d.%03d seconds", num_runs, sum/1000, sum%1000);
        }

        // Copy denoised images back to the CPU
        unsigned int num_layers = (unsigned int)layers.size();
        auto aov_it = g_input_aov.begin();
        std::vector<float> beauty_out_f4(buffer_size);
        for (unsigned int i = 0; i < num_layers; i++)
        {
            if (i == 0)
            {
                CU_CHECK(cudaMemcpy(beauty_out_f4.data(), (void*)layers[0].output.data, sizeof(float) * buffer_size, cudaMemcpyDeviceToHost));
            }
            else
            {
                OIIO::ROI aov_roi = OIIO::get_roi_full(aov_it->second.data->spec());
                CU_CHECK(cudaMemcpy(&host_scratch[0], (void*)layers[i].output.data, sizeof(float) * buffer_size, cudaMemcpyDeviceToHost));
                imageConvertFormat(&host_scratch[0], 4, &aov_pixels[0][0], aov_roi.nchannels(), b_width, b_height);
                aov_it++;
            }
        }

        // Copy internal data back to the CPU
        if (!output_internal_data_filename.empty())
        {
            const std::string oid_path = sequence_mode ? expandFramePattern(output_internal_data_filename, frame) : output_internal_data_filename;
            size_t internal_size = b_width * b_height * denoiser_sizes.internalGuideLayerPixelSizeInBytes;
            std::vector<char> idata(internal_size);
            CU_CHECK(cudaMemcpy((void*)&idata[0], (void*)guide_layer.outputInternalGuideLayer.data, internal_size, cudaMemcpyDeviceToHost));

            std::ofstream file( oid_path.c_str(), std::ios::binary);
            if (file.is_open())
            {
                file.write(&idata[0], internal_size);
                PrintInfo("Wrote denoiser-internal data: %s", oid_path.c_str());
            }
            else
            {
                PrintError(" Could not save file %s", oid_path.c_str());
            }
        }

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

        // Save all the additional AOVs that have been denoised
        aov = 0;
        for (auto& it : g_input_aov)
        {
            auto& a = it.second;
            OIIO::ROI aov_roi = OIIO::get_roi_full(a.data->spec());
            if (!a.data->set_pixels(aov_roi, OIIO::TypeDesc::FLOAT, &aov_pixels[aov][0]))
                PrintError("Something went wrong setting pixels of file %s", a.filename.c_str());
            std::string aov_out_path = a.output_filename;
            int ext_loc = (int)a.output_filename.find_last_of(".");
            const char* ext_c = aov_out_path.c_str() + ext_loc;
            aov_out_path = aov_out_path.substr(0, ext_loc) + out_suffix + ext_c;

            if (a.data->write(aov_out_path))
                PrintInfo("Written out: %s", aov_out_path.c_str());
            else
            {
                PrintError("Could not save file %s", aov_out_path.c_str());
                PrintError("[OIIO]: %s", a.data->geterror().c_str());
            }
            aov++;
        }
    } // end frame loop

    if (write_future.valid())
        write_future.get();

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

