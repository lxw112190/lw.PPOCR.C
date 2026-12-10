using System;
using System.ComponentModel;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using LwPpocrCSharp;

namespace LwPpocrWinForms
{
    [StructLayout(LayoutKind.Sequential)]
    internal struct LayoutRegion
    {
        public uint ClassId, ReadingOrder;
        public float Score;
        public int Left, Top, Right, Bottom;
        public float X1, Y1, X2, Y2, X3, Y3, X4, Y4;
    }

    internal sealed class LayoutAnalysis
    {
        public DecodedBgrImage Source;
        public LayoutRegion[] Regions;
        public float[] Deformation;
    }

    internal static class DocumentLayout
    {
        private const string Dll = "lw_ppocr_c.dll";

        [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
        private static extern int lw_document_layout_v4_create(
            IntPtr model, IntPtr options, out IntPtr layout, ref LwError error);
        [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
        private static extern void lw_document_layout_free(IntPtr layout);
        [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
        private static extern int lw_document_layout_v4_analyze_bgr_u8(
            IntPtr layout, [In] byte[] source, ulong bytes, uint width, uint height, uint stride,
            float threshold, [Out] LayoutRegion[] regions, uint capacity, out uint count,
            [Out] float[] deformation, ref LwError error);
        [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
        private static extern int lw_document_layout_v4_rectify_bgr_u8(
            [In] byte[] source, ulong bytes, uint width, uint height, uint stride,
            ref LayoutRegion region, [In] float[] deformation, [Out] byte[] crop, ulong capacity,
            out uint cropWidth, out uint cropHeight, out ulong cropBytes, out uint correction);

        internal static LayoutAnalysis Analyze(string model, string image, ulong maxPixels)
        {
            if (Marshal.SizeOf(typeof(LayoutRegion)) != 60)
                throw new PlatformNotSupportedException("原生版面区域 ABI 不匹配。");
            DecodedBgrImage source = NativeOcr.DecodeToBgr(File.ReadAllBytes(image), maxPixels);
            LwError error = NativeOcr.CreateError();
            IntPtr handle = IntPtr.Zero;
            IntPtr path = NativeOcr.AllocUtf8(model);
            try
            {
                int status = lw_document_layout_v4_create(path, IntPtr.Zero, out handle, ref error);
                if (status != 0) throw NativeOcr.NativeFailure("加载 PP-DocLayoutV4 失败", status, error);
                LayoutRegion[] regions = new LayoutRegion[300];
                float[] deformation = new float[5];
                uint count;
                status = lw_document_layout_v4_analyze_bgr_u8(handle, source.Pixels,
                    (ulong)source.Pixels.LongLength, (uint)source.Width, (uint)source.Height,
                    (uint)source.Stride, 0.5f, regions, (uint)regions.Length, out count,
                    deformation, ref error);
                if (status != 0) throw NativeOcr.NativeFailure("版面分析失败", status, error);
                if (count > regions.Length) throw new InvalidOperationException("原生版面返回了无效结果数量。");
                Array.Resize(ref regions, (int)count);
                return new LayoutAnalysis { Source = source, Regions = regions, Deformation = deformation };
            }
            finally
            {
                if (handle != IntPtr.Zero) lw_document_layout_free(handle);
                Marshal.FreeHGlobal(path);
            }
        }

        internal static Bitmap Rectify(LayoutAnalysis page, LayoutRegion region, out uint correction)
        {
            DecodedBgrImage source = page.Source;
            uint width, height;
            ulong bytes;
            int status = lw_document_layout_v4_rectify_bgr_u8(source.Pixels,
                (ulong)source.Pixels.LongLength, (uint)source.Width, (uint)source.Height,
                (uint)source.Stride, ref region, page.Deformation, null, 0,
                out width, out height, out bytes, out correction);
            if (status != 0 || bytes > Int32.MaxValue)
                throw new InvalidOperationException("区域矫正尺寸无效，状态 " + status);
            if (bytes == 0) return null;
            byte[] pixels = new byte[(int)bytes];
            status = lw_document_layout_v4_rectify_bgr_u8(source.Pixels,
                (ulong)source.Pixels.LongLength, (uint)source.Width, (uint)source.Height,
                (uint)source.Stride, ref region, page.Deformation, pixels, bytes,
                out width, out height, out bytes, out correction);
            if (status != 0) throw new InvalidOperationException("区域矫正失败，状态 " + status);
            return BitmapFromBgr(pixels, (int)width, (int)height, checked((int)width * 3));
        }

        internal static Bitmap BitmapFromBgr(byte[] pixels, int width, int height, int stride)
        {
            Bitmap result = new Bitmap(width, height, PixelFormat.Format24bppRgb);
            try
            {
                BitmapData data = result.LockBits(new Rectangle(0, 0, width, height),
                    ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
                try
                {
                    for (int row = 0; row < height; ++row)
                        Marshal.Copy(pixels, row * stride, new IntPtr(data.Scan0.ToInt64() + row * data.Stride), width * 3);
                }
                finally { result.UnlockBits(data); }
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }
    }

    internal sealed class DocumentLayoutForm : Form
    {
        private static readonly string[] Labels = {
            "摘要", "算法", "旁注", "图表", "内容", "独立公式", "文档标题", "图注", "页脚", "页脚图片",
            "脚注", "公式编号", "页眉", "页眉图片", "图片", "行内公式", "页码", "段落标题", "参考文献",
            "参考内容", "印章", "表格", "正文", "竖排文本", "图表脚注"
        };
        private readonly PictureBox source = new PictureBox();
        private readonly PictureBox corrected = new PictureBox();
        private readonly ListBox regions = new ListBox();
        private readonly Label status = new Label();
        private readonly Button analyze = new Button { Text = "分析版面", AutoSize = true, Name = "analyzeLayout" };
        private readonly Button selectModel = new Button { Text = "选择 V4 模型", AutoSize = true };
        private readonly Button save = new Button { Text = "保存矫正图", AutoSize = true, Enabled = false };
        private readonly string imagePath;
        private readonly ulong maxPixels;
        private string modelPath;
        private LayoutAnalysis analysis;
        private bool busy;

        internal DocumentLayoutForm(string imagePath, string ocrModelDirectory, ulong maxPixels)
        {
            this.imagePath = imagePath;
            this.maxPixels = maxPixels;
            modelPath = FindModel(ocrModelDirectory);
            Text = "PP-DocLayoutV4 · 区域矫正";
            Width = 1180;
            Height = 780;
            MinimumSize = new Size(760, 500);
            StartPosition = FormStartPosition.CenterParent;

            FlowLayoutPanel tools = new FlowLayoutPanel { Dock = DockStyle.Top, Height = 38, Padding = new Padding(8, 2, 0, 0) };
            tools.Controls.AddRange(new Control[] { analyze, selectModel, save });
            TableLayoutPanel views = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 2 };
            views.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 59));
            views.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 41));
            views.RowStyles.Add(new RowStyle(SizeType.Percent, 48));
            views.RowStyles.Add(new RowStyle(SizeType.Percent, 52));
            FormatPreview(source, "原图与检测区域");
            FormatPreview(corrected, "矫正后的区域");
            views.Controls.Add(source, 0, 0);
            views.SetRowSpan(source, 2);
            regions.Dock = DockStyle.Fill;
            regions.AccessibleName = "版面区域和阅读顺序";
            views.Controls.Add(regions, 1, 0);
            views.Controls.Add(corrected, 1, 1);
            status.Dock = DockStyle.Bottom;
            status.Height = 42;
            status.Padding = new Padding(8, 5, 8, 0);
            Controls.Add(views);
            Controls.Add(status);
            Controls.Add(tools);
            analyze.Click += delegate { StartAnalysis(); };
            selectModel.Click += SelectModel;
            regions.SelectedIndexChanged += delegate { PreviewRegion(); };
            source.Paint += PaintRegions;
            save.Click += SaveRegion;
            FormClosing += delegate(object sender, FormClosingEventArgs e) { e.Cancel = busy; };
            FormClosed += delegate { ReplaceImage(source, null); ReplaceImage(corrected, null); };
            status.Text = modelPath == null ? "请选择官方 PP-DocLayoutV4 inference.onnx。" : "就绪";
            Shown += delegate { if (modelPath != null) StartAnalysis(); };
        }

        private static string FindModel(string ocrDirectory)
        {
            string baseDirectory = AppDomain.CurrentDomain.BaseDirectory;
            string current = Path.GetFullPath(String.IsNullOrEmpty(ocrDirectory) ? "." : ocrDirectory);
            string[] roots = { Path.Combine(baseDirectory, "models"), current, Path.GetDirectoryName(current) };
            foreach (string root in roots)
            {
                if (root == null) continue;
                string model = Path.Combine(Path.Combine(Path.Combine(root, "extensions"), "PP-DocLayoutV4"), "inference.onnx");
                if (File.Exists(model)) return model;
            }
            return null;
        }

        private static void FormatPreview(PictureBox box, string name)
        {
            box.AccessibleName = name;
            box.Dock = DockStyle.Fill;
            box.SizeMode = PictureBoxSizeMode.Zoom;
            box.BackColor = Color.FromArgb(238, 242, 247);
        }

        private void SelectModel(object sender, EventArgs e)
        {
            using (OpenFileDialog dialog = new OpenFileDialog())
            {
                dialog.Title = "选择 PP-DocLayoutV4 模型";
                dialog.Filter = "ONNX 模型 (*.onnx)|*.onnx";
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                modelPath = dialog.FileName;
                StartAnalysis();
            }
        }

        private void StartAnalysis()
        {
            if (busy) return;
            if (modelPath == null) { SelectModel(this, EventArgs.Empty); return; }
            busy = true;
            analyze.Enabled = selectModel.Enabled = regions.Enabled = save.Enabled = false;
            status.Text = "正在加载 PP-DocLayoutV4 并分析版面…";
            string selected = modelPath;
            BackgroundWorker worker = new BackgroundWorker();
            worker.DoWork += delegate(object sender, DoWorkEventArgs e)
            {
                e.Result = DocumentLayout.Analyze(selected, imagePath, maxPixels);
            };
            worker.RunWorkerCompleted += delegate(object sender, RunWorkerCompletedEventArgs e)
            {
                try
                {
                    if (e.Error != null) throw e.Error;
                    analysis = (LayoutAnalysis)e.Result;
                    ReplaceImage(source, DocumentLayout.BitmapFromBgr(analysis.Source.Pixels,
                        analysis.Source.Width, analysis.Source.Height, analysis.Source.Stride));
                    ReplaceImage(corrected, null);
                    regions.Items.Clear();
                    for (int i = 0; i < analysis.Regions.Length; ++i)
                    {
                        LayoutRegion item = analysis.Regions[i];
                        string label = item.ClassId < Labels.Length ? Labels[item.ClassId] : "未知";
                        string order = item.ReadingOrder == 0 ? "—" : item.ReadingOrder.ToString();
                        regions.Items.Add(String.Format("{0}  {1}  {2:P1}", order, label, item.Score));
                    }
                    status.Text = analysis.Regions.Length == 0 ? "没有检测到版面区域。" : "选择右侧区域查看矫正图。";
                    if (regions.Items.Count > 0) regions.SelectedIndex = 0;
                }
                catch (Exception error)
                {
                    status.Text = error.Message;
                }
                finally
                {
                    busy = false;
                    analyze.Enabled = selectModel.Enabled = regions.Enabled = true;
                    save.Enabled = corrected.Image != null;
                    worker.Dispose();
                }
            };
            worker.RunWorkerAsync();
        }

        private void PreviewRegion()
        {
            source.Invalidate();
            ReplaceImage(corrected, null);
            save.Enabled = false;
            if (analysis == null || regions.SelectedIndex < 0) return;
            try
            {
                uint mode;
                Bitmap crop = DocumentLayout.Rectify(analysis, analysis.Regions[regions.SelectedIndex], out mode);
                ReplaceImage(corrected, crop);
                save.Enabled = crop != null;
                string method = mode == 2 ? "透视矫正" : mode == 1 ? "旋转校正" : "原图裁剪";
                status.Text = crop == null ? "此区域没有可预览的像素。" :
                    String.Format("{0} 个区域 · {1} · {2} × {3}", analysis.Regions.Length, method, crop.Width, crop.Height);
            }
            catch (Exception error) { status.Text = error.Message; }
        }

        private void PaintRegions(object sender, PaintEventArgs e)
        {
            if (analysis == null || source.Image == null) return;
            float scale = Math.Min((float)source.ClientSize.Width / analysis.Source.Width,
                (float)source.ClientSize.Height / analysis.Source.Height);
            float x = (source.ClientSize.Width - analysis.Source.Width * scale) / 2;
            float y = (source.ClientSize.Height - analysis.Source.Height * scale) / 2;
            using (Pen normal = new Pen(Color.SeaGreen, 1.5f))
            using (Pen selected = new Pen(Color.RoyalBlue, 3))
            {
                for (int i = 0; i < analysis.Regions.Length; ++i)
                {
                    LayoutRegion r = analysis.Regions[i];
                    e.Graphics.DrawPolygon(i == regions.SelectedIndex ? selected : normal, new[] {
                        new PointF(x + r.X1 * scale, y + r.Y1 * scale), new PointF(x + r.X2 * scale, y + r.Y2 * scale),
                        new PointF(x + r.X3 * scale, y + r.Y3 * scale), new PointF(x + r.X4 * scale, y + r.Y4 * scale)
                    });
                }
            }
        }

        private void SaveRegion(object sender, EventArgs e)
        {
            if (corrected.Image == null) return;
            using (SaveFileDialog dialog = new SaveFileDialog { Filter = "PNG 图片 (*.png)|*.png", FileName = "region.png" })
            {
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                try { corrected.Image.Save(dialog.FileName, ImageFormat.Png); }
                catch (Exception error) { status.Text = error.Message; }
            }
        }

        private static void ReplaceImage(PictureBox box, Image image)
        {
            Image replaced = box.Image;
            box.Image = image;
            if (replaced != null) replaced.Dispose();
        }
    }
}
