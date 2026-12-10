using System;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Windows.Forms;
using LwPpocrCSharp;

internal static class WinFormsPackageSmoke
{
    [STAThread]
    private static int Main(string[] args)
    {
        try
        {
            if (args.Length != 2) throw new ArgumentException("usage: smoke <package> <golden-dir>");
            string package = Path.GetFullPath(args[0]);
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            // Load the actual packaged assembly, not a duplicate compile of its sources.
            Assembly assembly = typeof(NativeOcr).Assembly;
            string version = System.Text.RegularExpressions.Regex.Match(
                File.ReadAllText(Path.Combine(package, "BUILD-INFO.txt")),
                @"Product: lw\.PPOCR\.C ([0-9]+\.[0-9]+\.[0-9]+)").Groups[1].Value;
            if (version.Length == 0 || assembly.GetName().Version.ToString() != version + ".0")
                throw new InvalidOperationException("unexpected demo version");
            Type formType = assembly.GetType("LwPpocrWinForms.MainForm", true);
            using (Form form = (Form)Activator.CreateInstance(formType, new object[] { Path.Combine(package, "models") }))
            {
                if (form.Controls.Count == 0) throw new InvalidOperationException("empty WinForms UI");
            }
            foreach (string variant in new string[] { "tiny", "small", "medium" })
            {
                string models = variant == "tiny" ? Path.Combine(package, "models") : Path.Combine(package, "models", variant);
                string golden = File.ReadAllText(Path.Combine(args[1], "web-ppocrv6-" + variant + ".json"));
                string expected = System.Text.RegularExpressions.Regex.Match(golden,
                    "\"expected_text_sha256\"\\s*:\\s*\"([a-f0-9]{64})\"").Groups[1].Value;
                if (expected.Length != 64) throw new InvalidOperationException("missing golden checksum");
                foreach (uint workers in new uint[] { 1u, 4u })
                using (NativeOcr engine = new NativeOcr(Path.Combine(models, "det.onnx"),
                    Path.Combine(models, "cls.onnx"), Path.Combine(models, "rec.onnx"),
                    Path.Combine(models, "ppocr_keys.txt"), true, workers))
                {
                    OcrResponse result = engine.RecognizeEncoded(File.ReadAllBytes(Path.Combine(models, "sample.jpg")));
                    if (!result.ok || result.result.Count != 16) throw new InvalidOperationException("invalid result");
                    string text = String.Join("\n", result.result.Select(line => line.text));
                    string actual;
                    using (SHA256 hash = SHA256.Create())
                        actual = BitConverter.ToString(hash.ComputeHash(Encoding.UTF8.GetBytes(text))).Replace("-", "").ToLowerInvariant();
                    if (actual != expected) throw new InvalidOperationException(variant + " full text checksum: " + actual);
                    Console.WriteLine(variant + " workers=" + workers + " lines=16 sha256=" + actual);
                    if (variant == "tiny" && workers == 4u)
                    {
                        string sample = Path.Combine(models, "sample.jpg");
                        OcrResponse restricted = engine.RecognizeFile(sample, "0123456789", "0");
                        string digits = String.Concat(restricted.result.Select(line => line.text));
                        if (digits.Length == 0 || digits.Any(ch => ch < '1' || ch > '9'))
                            throw new InvalidOperationException("CTC allow/block filter failed");
                        string restored = String.Join("\n", engine.RecognizeFile(sample).result.Select(line => line.text));
                        if (restored != text) throw new InvalidOperationException("CTC filter leaked to the next call");
                    }
                }
            }
            VerifyLayout(package, assembly);
            Console.WriteLine("packaged WinForms UI, six OCR cases, character filters and rectified layout: PASS");
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error);
            return 1;
        }
    }

    private static void VerifyLayout(string package, Assembly assembly)
    {
        string models = Path.Combine(package, "models");
        string sample = Path.Combine(models, "sample.jpg");
        string model = Path.Combine(models, "extensions", "PP-DocLayoutV4", "inference.onnx");
        Type window = assembly.GetType("LwPpocrWinForms.DocumentLayoutForm", true);
        using (Form form = (Form)Activator.CreateInstance(window, BindingFlags.Instance | BindingFlags.NonPublic,
            null, new object[] { sample, models, NativeOcr.DefaultMaxImagePixels }, null))
        {
            if (form.Controls.Find("analyzeLayout", true).Length != 1)
                throw new InvalidOperationException("missing PP-DocLayoutV4 command");
        }
        Type layout = assembly.GetType("LwPpocrWinForms.DocumentLayout", true);
        object analysis = layout.GetMethod("Analyze", BindingFlags.NonPublic | BindingFlags.Static).Invoke(
            null, new object[] { model, sample, NativeOcr.DefaultMaxImagePixels });
        Array regions = (Array)analysis.GetType().GetField("Regions").GetValue(analysis);
        if (regions.Length == 0) throw new InvalidOperationException("packaged layout returned no regions");
        object[] arguments = { analysis, regions.GetValue(0), 0u };
        MethodInfo rectify = layout.GetMethod("Rectify", BindingFlags.NonPublic | BindingFlags.Static);
        using (Bitmap crop = (Bitmap)rectify.Invoke(null, arguments))
        {
            if (crop == null || crop.Width < 2 || crop.Height < 2)
                throw new InvalidOperationException("packaged layout returned an empty crop");
            Console.WriteLine("layout regions=" + regions.Length + " crop=" + crop.Width + "x" + crop.Height);
        }
        // Also exercise the perspective path. The built-in example is already upright.
        float[] deformation = (float[])analysis.GetType().GetField("Deformation").GetValue(analysis);
        Array.Copy(new[] { 3f, 1f, 4f, 0.02f, -0.03f }, deformation, deformation.Length);
        using (Bitmap crop = (Bitmap)rectify.Invoke(null, arguments))
        {
            if (crop == null || (uint)arguments[2] != 2u)
                throw new InvalidOperationException("packaged perspective correction did not run");
        }
    }
}
