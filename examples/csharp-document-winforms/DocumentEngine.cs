using System.Diagnostics;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using System.Text;

namespace DocumentDemo;

internal enum DocumentMode
{
    Ocr, Orientation, Layout, TableClass, Table, Unwarp, Seal, LayoutV4
}

internal sealed record DemoResult(string Text, Bitmap? Preview = null, string? Html = null);

internal sealed class DocumentEngine
{
    private readonly string root;
    private readonly string binaries;
    private string TinySample => Path.Combine(root, "models", "ppocrv6-tiny", "sample.jpg");

    internal string Sample(DocumentMode mode)
    {
        string? name = mode switch
        {
            DocumentMode.Layout or DocumentMode.LayoutV4 => "layout.jpg",
            DocumentMode.Table or DocumentMode.TableClass => "table-wireless.png",
            DocumentMode.Unwarp => "unwarp.jpg",
            DocumentMode.Seal => "seal.png",
            _ => null
        };
        if (name != null)
        {
            string downloaded = Path.Combine(root, "build", "document-winforms", "samples", name);
            if (File.Exists(downloaded)) return downloaded;
            string local = Path.Combine(root, "build", "SimdPaddleOCR-upstream", "test", "assets", "v3", name);
            if (File.Exists(local)) return local;
            throw new FileNotFoundException(name + " is missing. Run Start-Demo.ps1 -FetchSamples or open your own image.");
        }
        return TinySample;
    }

    internal DocumentEngine(string root, string binaries)
    {
        this.root = Path.GetFullPath(root);
        this.binaries = Path.GetFullPath(binaries);
        string library = Require(Path.Combine(this.binaries, "lw_ppocr_c.dll"));
        var module = new Lazy<IntPtr>(() => NativeLibrary.Load(library));
        NativeLibrary.SetDllImportResolver(typeof(DocumentEngine).Assembly,
            (name, _, _) => name == "lw_ppocr_c" ? module.Value : IntPtr.Zero);
    }

    internal async Task<DemoResult> RunAsync(Bitmap image, DocumentMode mode, string language, bool correctOrientation,
        string allowed, string blocked, int cropIndex)
    {
        byte[] pixels = ReadPixels(image);
        int width = image.Width, height = image.Height;
        if (mode is DocumentMode.Orientation or DocumentMode.TableClass)
        {
            (uint label, float score) = Classify(pixels, width, height, mode == DocumentMode.TableClass);
            if (mode == DocumentMode.TableClass)
                return new DemoResult($"表格类型：{(label == 0 ? "有线" : "无线")}   置信度：{score:P2}");
            Bitmap preview = new(image);
            preview.RotateFlip(label switch
            {
                90 => RotateFlipType.Rotate270FlipNone,
                180 => RotateFlipType.Rotate180FlipNone,
                270 => RotateFlipType.Rotate90FlipNone,
                _ => RotateFlipType.RotateNoneFlipNone
            });
            return new DemoResult($"原图方向：{label}°   置信度：{score:P2}", preview);
        }
        if (mode == DocumentMode.Unwarp)
            pixels = Unwarp(pixels, width, height);

        string temp = Path.Combine(Path.GetTempPath(), "lw-ppocr-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try
        {
            string input = Path.Combine(temp, "page.ppm");
            WritePpm(input, pixels, width, height);
            string tiny = Path.GetDirectoryName(TinySample)!;
            string rec = language == "Tiny" ? Path.Combine(tiny, "rec.onnx")
                : Model(language + "_PP-OCRv5_mobile_rec", "inference.onnx");
            string dictionary = language == "Tiny" ? Path.Combine(tiny, "ppocr_keys.txt")
                : Model(language + "_PP-OCRv5_mobile_rec", "dict.txt");
            if (mode == DocumentMode.Layout)
                return new DemoResult(await RunTool("lw-detect-ppm", Model("PP-DocLayoutV3", "inference.onnx"),
                    input, "--layout-polygons"));
            if (mode == DocumentMode.LayoutV4)
            {
                var layoutArgs = new List<string> { Model("PP-DocLayoutV4", "inference.onnx"), input, "--layout-v4" };
                string crop = Path.Combine(temp, "region.ppm");
                if (cropIndex > 0)
                    layoutArgs.AddRange(new[] { "--rectify-region", cropIndex.ToString(System.Globalization.CultureInfo.InvariantCulture), crop });
                string layoutOutput = await RunTool("lw-detect-ppm", layoutArgs.ToArray());
                return new DemoResult(layoutOutput, cropIndex > 0 ? ReadRectifiedPpm(crop) : null);
            }
            if (mode == DocumentMode.Seal)
            {
                var sealArgs = new List<string> { Model("PP-OCRv4_mobile_seal_det", "inference.onnx"),
                    input, "--seal-rec", Require(rec), Require(dictionary) };
                AddCharacterFilter(sealArgs, allowed, blocked);
                return new DemoResult(await RunTool("lw-detect-ppm", sealArgs.ToArray()));
            }

            var args = new List<string> { Require(Path.Combine(tiny, "det.onnx")),
                Require(Path.Combine(tiny, "cls.onnx")), Require(rec), Require(dictionary), input, "960" };
            if (correctOrientation && mode == DocumentMode.Ocr)
                args.Add(Model("doc_ori", "PP-LCNet_x1_0_doc_ori.onnx"));
            if (mode == DocumentMode.Table)
            {
                string assets = Path.Combine(root, "build", "document-winforms", "slanet");
                args.AddRange(new[] { "--table", Require(Path.Combine(assets, "encoder.onnx")),
                    Require(Path.Combine(assets, "decoder.bin")) });
            }
            AddCharacterFilter(args, allowed, blocked);
            string output = await RunTool("lw-ocr-ppm", args.ToArray());
            string? html = output.Split('\n').FirstOrDefault(line => line.StartsWith("table_html=", StringComparison.Ordinal));
            return new DemoResult(output, mode == DocumentMode.Unwarp ? MakeBitmap(pixels, width, height) : null,
                html?["table_html=".Length..].Trim());
        }
        finally
        {
            Directory.Delete(temp, true);
        }
    }

    private static void AddCharacterFilter(List<string> args, string allowed, string blocked)
    {
        if (allowed.Length > 0) args.AddRange(new[] { "--allow-chars", allowed });
        if (blocked.Length > 0) args.AddRange(new[] { "--block-chars", blocked });
    }

    private string Model(string directory, string name) =>
        Require(Path.Combine(root, "models", "extensions", directory, name));

    private static string Require(string path) =>
        File.Exists(path) ? path : throw new FileNotFoundException("找不到所需文件：" + path);

    private async Task<string> RunTool(string executable, params string[] args)
    {
        var start = new ProcessStartInfo(Require(Path.Combine(binaries, executable + ".exe")))
        {
            UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true,
            RedirectStandardError = true, StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
        };
        foreach (string arg in args) start.ArgumentList.Add(arg);
        using Process process = Process.Start(start) ?? throw new InvalidOperationException("无法启动 OCR 工具");
        Task<string> output = process.StandardOutput.ReadToEndAsync();
        Task<string> error = process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync();
        if (process.ExitCode != 0) throw new InvalidOperationException(await error + await output);
        return await output;
    }

    private static byte[] ReadPixels(Bitmap source)
    {
        using var image = new Bitmap(source.Width, source.Height, PixelFormat.Format24bppRgb);
        using (Graphics graphics = Graphics.FromImage(image))
        {
            graphics.Clear(Color.White);
            var bounds = new Rectangle(0, 0, source.Width, source.Height);
            graphics.DrawImage(source, bounds, bounds, GraphicsUnit.Pixel);
        }
        byte[] pixels = new byte[checked(image.Width * image.Height * 3)];
        CopyPixels(image, pixels, false);
        return pixels;
    }

    private static Bitmap MakeBitmap(byte[] pixels, int width, int height)
    {
        var image = new Bitmap(width, height, PixelFormat.Format24bppRgb);
        CopyPixels(image, pixels, true);
        return image;
    }

    private static Bitmap ReadRectifiedPpm(string path)
    {
        byte[] file = File.ReadAllBytes(path);
        if (file.Length < 10) throw new InvalidDataException("区域裁剪文件格式错误");
        int dimensionsEnd = Array.IndexOf(file, (byte)'\n', 3);
        if (dimensionsEnd < 0 || !file.AsSpan(0, 3).SequenceEqual("P6\n"u8) ||
            dimensionsEnd + 5 > file.Length || !file.AsSpan(dimensionsEnd + 1, 4).SequenceEqual("255\n"u8))
            throw new InvalidDataException("区域裁剪文件格式错误");
        string[] dimensions = Encoding.ASCII.GetString(file, 3, dimensionsEnd - 3).Split(' ');
        if (dimensions.Length != 2 || !int.TryParse(dimensions[0], out int width) ||
            !int.TryParse(dimensions[1], out int height) || width <= 0 || height <= 0)
            throw new InvalidDataException("区域裁剪尺寸错误");
        byte[] pixels = file[(dimensionsEnd + 5)..];
        if (pixels.Length != (long)width * height * 3)
            throw new InvalidDataException("区域裁剪像素数据不完整");
        for (int i = 0; i < pixels.Length; i += 3)
            (pixels[i], pixels[i + 2]) = (pixels[i + 2], pixels[i]);
        return MakeBitmap(pixels, width, height);
    }

    private static void CopyPixels(Bitmap image, byte[] pixels, bool write)
    {
        BitmapData locked = image.LockBits(new Rectangle(0, 0, image.Width, image.Height),
            write ? ImageLockMode.WriteOnly : ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        try
        {
            int row = image.Width * 3;
            for (int y = 0; y < image.Height; ++y)
            {
                IntPtr ptr = IntPtr.Add(locked.Scan0, y * locked.Stride);
                if (write) Marshal.Copy(pixels, y * row, ptr, row);
                else Marshal.Copy(ptr, pixels, y * row, row);
            }
        }
        finally { image.UnlockBits(locked); }
    }

    private static void WritePpm(string path, byte[] bgr, int width, int height)
    {
        using var stream = File.Create(path);
        stream.Write(Encoding.ASCII.GetBytes($"P6\n{width} {height}\n255\n"));
        byte[] row = new byte[width * 3];
        for (int y = 0; y < height; ++y)
        {
            int offset = y * row.Length;
            for (int i = 0; i < row.Length; i += 3)
            {
                row[i] = bgr[offset + i + 2];
                row[i + 1] = bgr[offset + i + 1];
                row[i + 2] = bgr[offset + i];
            }
            stream.Write(row);
        }
    }

    private (uint, float) Classify(byte[] pixels, int width, int height, bool table)
    {
        IntPtr handle;
        int status = table
            ? lw_table_classifier_create(Model("PP-LCNet_x1_0_table_cls", "inference.onnx"), out handle, IntPtr.Zero)
            : lw_document_orientation_create(Model("doc_ori", "PP-LCNet_x1_0_doc_ori.onnx"), out handle, IntPtr.Zero);
        Check(status);
        try
        {
            var run = table ? (Classifier)lw_table_classifier_classify_bgr_u8 : lw_document_orientation_classify_bgr_u8;
            Check(run(handle, pixels, (ulong)pixels.Length, width, height, width * 3,
                out uint label, out float score, IntPtr.Zero));
            return (label, score);
        }
        finally { lw_document_orientation_free(handle); }
    }

    private byte[] Unwarp(byte[] pixels, int width, int height)
    {
        Check(lw_document_unwarper_create(Model("UVDoc", "inference.onnx"), out IntPtr handle, IntPtr.Zero));
        try
        {
            byte[] output = new byte[pixels.Length];
            Check(lw_document_unwarper_run_bgr_u8(handle, pixels, (ulong)pixels.Length, width, height, width * 3,
                output, (ulong)output.Length, width * 3, IntPtr.Zero));
            return output;
        }
        finally { lw_document_unwarper_free(handle); }
    }

    private static void Check(int status)
    {
        if (status != 0) throw new InvalidOperationException($"原生模型返回错误码 {status}");
    }

    private delegate int Classifier(IntPtr handle, byte[] pixels, ulong bytes, int width, int height,
        int stride, out uint label, out float score, IntPtr error);

    [DllImport("lw_ppocr_c", CallingConvention = CallingConvention.Cdecl)]
    private static extern int lw_document_orientation_create([MarshalAs(UnmanagedType.LPUTF8Str)] string path, out IntPtr handle, IntPtr error);
    [DllImport("lw_ppocr_c", CallingConvention = CallingConvention.Cdecl)]
    private static extern int lw_table_classifier_create([MarshalAs(UnmanagedType.LPUTF8Str)] string path, out IntPtr handle, IntPtr error);
    [DllImport("lw_ppocr_c", CallingConvention = CallingConvention.Cdecl)]
    private static extern void lw_document_orientation_free(IntPtr handle);
    [DllImport("lw_ppocr_c", CallingConvention = CallingConvention.Cdecl)]
    private static extern int lw_document_orientation_classify_bgr_u8(IntPtr handle, byte[] pixels, ulong bytes, int width, int height, int stride, out uint label, out float score, IntPtr error);
    [DllImport("lw_ppocr_c", CallingConvention = CallingConvention.Cdecl)]
    private static extern int lw_table_classifier_classify_bgr_u8(IntPtr handle, byte[] pixels, ulong bytes, int width, int height, int stride, out uint label, out float score, IntPtr error);
    [DllImport("lw_ppocr_c", CallingConvention = CallingConvention.Cdecl)]
    private static extern int lw_document_unwarper_create([MarshalAs(UnmanagedType.LPUTF8Str)] string path, out IntPtr handle, IntPtr error);
    [DllImport("lw_ppocr_c", CallingConvention = CallingConvention.Cdecl)]
    private static extern void lw_document_unwarper_free(IntPtr handle);
    [DllImport("lw_ppocr_c", CallingConvention = CallingConvention.Cdecl)]
    private static extern int lw_document_unwarper_run_bgr_u8(IntPtr handle, byte[] input, ulong inputBytes, int width, int height, int inputStride,
        [Out] byte[] output, ulong outputBytes, int outputStride, IntPtr error);
}
