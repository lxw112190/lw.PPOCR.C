using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using LwPpocrCSharp;

namespace LwPpocrWinForms
{
    internal sealed class MainForm : Form
    {
        private static class NativeMethods
        {
            [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
            internal static extern IntPtr GetModuleHandle(string moduleName);

            [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
            internal static extern uint GetModuleFileName(
                IntPtr module, StringBuilder path, int capacity);
        }

        private sealed class RecognitionTestResult
        {
            public OcrResponse Response;
            public double DecodeMilliseconds;
            public double[] OcrMilliseconds;
            public uint WarmupCount;
            public uint WorkerCount;
            public bool ClassifierEnabled;
        }

        private readonly Button openButton = new Button();
        private readonly Button initializeButton = new Button();
        private readonly Button recognizeButton = new Button();
        private readonly Button benchmarkButton = new Button();
        private readonly Button releaseButton = new Button();
        private readonly Button copyButton = new Button();
        private readonly Button exportTxtButton = new Button();
        private readonly Button exportJsonButton = new Button();
        private readonly Button clearHistoryButton = new Button();
        private readonly Button browseModelsButton = new Button();
        private readonly Button layoutButton = new Button();
        private readonly TextBox allowedInput = new TextBox();
        private readonly TextBox blockedInput = new TextBox();
        private readonly Button digitsButton = new Button();
        private readonly CheckBox classifierCheck = new CheckBox();
        private readonly NumericUpDown workerCountInput = new NumericUpDown();
        private readonly NumericUpDown warmupCountInput = new NumericUpDown();
        private readonly NumericUpDown iterationCountInput = new NumericUpDown();
        private readonly NumericUpDown maxImageMegapixelsInput = new NumericUpDown();
        private readonly Label imageMemoryHint = new Label();
        private readonly TextBox modelDirectoryInput = new TextBox();
        private readonly PictureBox picture = new PictureBox();
        private readonly RichTextBox output = new RichTextBox();
        private readonly ListView performanceHistory = new ListView();
        private readonly ToolStripStatusLabel statusLabel = new ToolStripStatusLabel();
        private readonly ToolStripStatusLabel runtimeLabel = new ToolStripStatusLabel();
        private NativeOcr engine;
        private bool engineUsesClassifier;
        private uint engineWorkerCount;
        private string engineModelDirectory;
        private string imagePath;
        private Bitmap originalImage;
        private Bitmap annotatedImage;
        private OcrExportSnapshot lastExport;
        private bool busy;

        public MainForm(string modelDirectory)
        {
            Text = "lw.PPOCR.C - C# WinForms OCR测试工具";
            Width = 1280;
            Height = 820;
            MinimumSize = new Size(940, 620);
            StartPosition = FormStartPosition.CenterScreen;
            AllowDrop = true;

            Controls.Add(CreateMainArea());
            Controls.Add(CreateToolbar(modelDirectory));
            Controls.Add(CreateStatusBar());

            openButton.Click += OpenImage;
            initializeButton.Click += InitializeEngine;
            recognizeButton.Click += delegate { StartRecognition(false); };
            benchmarkButton.Click += delegate { StartRecognition(true); };
            releaseButton.Click += delegate { ReleaseEngine(); };
            copyButton.Click += CopyResult;
            exportTxtButton.Click += ExportTxt;
            exportJsonButton.Click += ExportJson;
            clearHistoryButton.Click += delegate { performanceHistory.Items.Clear(); };
            browseModelsButton.Click += BrowseModelDirectory;
            layoutButton.Click += OpenLayout;
            digitsButton.Click += delegate { allowedInput.Text = "0123456789"; allowedInput.Focus(); };
            DragEnter += OnImageDragEnter;
            DragDrop += OnImageDragDrop;
            FormClosing += delegate { DisposeRuntimeObjects(); };

            statusLabel.Text = "请选择或拖入图片";
            UpdateRuntimeStatus();
            string samplePath = Path.Combine(modelDirectory, "sample.jpg");
            if (File.Exists(samplePath)) TryLoadImage(samplePath);
        }

        private Control CreateToolbar(string modelDirectory)
        {
            Panel toolbar = new Panel();
            toolbar.Dock = DockStyle.Top;
            toolbar.Height = 158;
            toolbar.Padding = new Padding(8, 6, 8, 4);

            FlowLayoutPanel actions = new FlowLayoutPanel();
            actions.Dock = DockStyle.Top;
            actions.Height = 40;
            actions.WrapContents = false;

            openButton.Text = "选择图片";
            initializeButton.Text = "初始化模型";
            recognizeButton.Text = "单次识别";
            benchmarkButton.Text = "性能测试";
            benchmarkButton.Width = 82;
            releaseButton.Text = "释放模型";
            clearHistoryButton.Text = "清空记录";

            classifierCheck.Text = "方向分类";
            classifierCheck.Checked = true;
            classifierCheck.AutoSize = true;
            classifierCheck.Margin = new Padding(12, 7, 3, 3);

            ConfigureNumeric(workerCountInput, 1, 16,
                IntPtr.Size == 8 ? Math.Min(8, Math.Max(1, Environment.ProcessorCount)) : 1, 42);
            ConfigureNumeric(warmupCountInput, 0, 20, 1, 42);
            ConfigureNumeric(iterationCountInput, 1, 100, 5, 48);

            actions.Controls.Add(openButton);
            actions.Controls.Add(initializeButton);
            actions.Controls.Add(recognizeButton);
            actions.Controls.Add(benchmarkButton);
            actions.Controls.Add(releaseButton);
            actions.Controls.Add(classifierCheck);
            actions.Controls.Add(CreateToolbarLabel("工作器"));
            actions.Controls.Add(workerCountInput);
            actions.Controls.Add(CreateToolbarLabel("预热"));
            actions.Controls.Add(warmupCountInput);
            actions.Controls.Add(CreateToolbarLabel("次数"));
            actions.Controls.Add(iterationCountInput);
            actions.Controls.Add(clearHistoryButton);

            TableLayoutPanel modelRow = new TableLayoutPanel();
            modelRow.Dock = DockStyle.Fill;
            modelRow.ColumnCount = 3;
            modelRow.RowCount = 1;
            modelRow.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            modelRow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100F));
            modelRow.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));

            Label modelLabel = new Label();
            modelLabel.Text = "模型目录";
            modelLabel.AutoSize = true;
            modelLabel.Anchor = AnchorStyles.Left;
            modelLabel.Margin = new Padding(4, 7, 7, 3);
            modelDirectoryInput.Text = modelDirectory;
            modelDirectoryInput.Dock = DockStyle.Fill;
            modelDirectoryInput.Margin = new Padding(0, 3, 7, 3);
            browseModelsButton.Text = "浏览...";
            browseModelsButton.AutoSize = true;

            modelRow.Controls.Add(modelLabel, 0, 0);
            modelRow.Controls.Add(modelDirectoryInput, 1, 0);
            modelRow.Controls.Add(browseModelsButton, 2, 0);
            toolbar.Controls.Add(modelRow);
            FlowLayoutPanel limits = new FlowLayoutPanel();
            limits.Dock = DockStyle.Bottom;
            limits.Height = 32;
            limits.WrapContents = false;
            limits.Controls.Add(CreateToolbarLabel("原图上限(百万像素)"));
            ConfigureNumeric(maxImageMegapixelsInput, 1, IntPtr.Size == 8 ? 200 : 40, 40, 65);
            maxImageMegapixelsInput.Increment = 10;
            maxImageMegapixelsInput.ValueChanged += delegate { UpdateImageMemoryHint(); };
            limits.Controls.Add(maxImageMegapixelsInput);
            imageMemoryHint.AutoSize = true;
            imageMemoryHint.Margin = new Padding(8, 7, 0, 3);
            limits.Controls.Add(imageMemoryHint);
            toolbar.Controls.Add(limits);
            FlowLayoutPanel filters = new FlowLayoutPanel();
            filters.Dock = DockStyle.Top;
            filters.Height = 36;
            filters.WrapContents = false;
            allowedInput.Width = blockedInput.Width = 144;
            allowedInput.MaxLength = blockedInput.MaxLength = 20000;
            allowedInput.AccessibleName = "字符白名单";
            blockedInput.AccessibleName = "字符黑名单";
            digitsButton.Text = "填入数字白名单";
            digitsButton.AutoSize = true;
            layoutButton.Text = "版面分析与区域矫正";
            layoutButton.AutoSize = true;
            filters.Controls.Add(CreateToolbarLabel(allowedInput.AccessibleName));
            filters.Controls.Add(allowedInput);
            filters.Controls.Add(CreateToolbarLabel(blockedInput.AccessibleName));
            filters.Controls.Add(blockedInput);
            filters.Controls.Add(digitsButton);
            filters.Controls.Add(layoutButton);
            toolbar.Controls.Add(filters);
            toolbar.Controls.Add(actions);
            UpdateImageMemoryHint();
            return toolbar;
        }

        private ulong SelectedMaxImagePixels
        {
            get { return (ulong)maxImageMegapixelsInput.Value * 1000000UL; }
        }

        private void UpdateImageMemoryHint()
        {
            ulong pixels = originalImage == null ? SelectedMaxImagePixels :
                (ulong)originalImage.Width * (ulong)originalImage.Height;
            imageMemoryHint.Text = (originalImage == null ? "按上限" : "当前图") +
                "仅BGR约 " + ((double)pixels * 3 / 1048576.0).ToString("F0") +
                " MiB；另需预览/模型内存，大图请减少并发";
            imageMemoryHint.ForeColor = SelectedMaxImagePixels > NativeOcr.DefaultMaxImagePixels
                ? Color.DarkOrange : SystemColors.ControlText;
        }

        private static void ConfigureNumeric(
            NumericUpDown input, decimal minimum, decimal maximum, decimal value, int width)
        {
            input.Minimum = minimum;
            input.Maximum = maximum;
            input.Value = value;
            input.Width = width;
            input.Margin = new Padding(2, 4, 5, 3);
            input.TextAlign = HorizontalAlignment.Center;
        }

        private static Label CreateToolbarLabel(string text)
        {
            Label label = new Label();
            label.Text = text;
            label.AutoSize = true;
            label.Margin = new Padding(7, 7, 0, 3);
            return label;
        }

        private Control CreateMainArea()
        {
            SplitContainer split = new SplitContainer();
            split.Dock = DockStyle.Fill;
            split.SplitterDistance = 760;

            picture.Dock = DockStyle.Fill;
            picture.BackColor = Color.FromArgb(34, 40, 49);
            picture.SizeMode = PictureBoxSizeMode.Zoom;
            split.Panel1.Padding = new Padding(8);
            split.Panel1.Controls.Add(picture);

            TabControl resultTabs = new TabControl();
            resultTabs.Dock = DockStyle.Fill;
            TabPage resultPage = new TabPage("识别结果");
            TabPage performancePage = new TabPage("性能记录");

            FlowLayoutPanel resultActions = new FlowLayoutPanel();
            resultActions.Dock = DockStyle.Top;
            resultActions.Height = 38;
            resultActions.Padding = new Padding(4, 4, 4, 2);
            resultActions.WrapContents = false;
            copyButton.Text = "复制全文";
            exportTxtButton.Text = "保存 TXT";
            exportJsonButton.Text = "保存 JSON";
            copyButton.AutoSize = true;
            exportTxtButton.AutoSize = true;
            exportJsonButton.AutoSize = true;
            resultActions.Controls.Add(copyButton);
            resultActions.Controls.Add(exportTxtButton);
            resultActions.Controls.Add(exportJsonButton);

            output.Dock = DockStyle.Fill;
            output.Font = new Font("Consolas", 10F);
            output.ReadOnly = true;
            output.WordWrap = false;
            resultPage.Controls.Add(output);
            resultPage.Controls.Add(resultActions);
            UpdateExportButtons();

            ConfigurePerformanceHistory();
            performancePage.Controls.Add(performanceHistory);
            resultTabs.TabPages.Add(resultPage);
            resultTabs.TabPages.Add(performancePage);
            split.Panel2.Padding = new Padding(0, 8, 8, 8);
            split.Panel2.Controls.Add(resultTabs);
            return split;
        }

        private void ConfigurePerformanceHistory()
        {
            performanceHistory.Dock = DockStyle.Fill;
            performanceHistory.View = View.Details;
            performanceHistory.FullRowSelect = true;
            performanceHistory.GridLines = true;
            performanceHistory.HideSelection = false;
            performanceHistory.Columns.Add("时间", 66);
            performanceHistory.Columns.Add("架构", 48);
            performanceHistory.Columns.Add("工作器", 55);
            performanceHistory.Columns.Add("CLS", 38);
            performanceHistory.Columns.Add("行数", 44);
            performanceHistory.Columns.Add("预热/次数", 68);
            performanceHistory.Columns.Add("平均ms", 68);
            performanceHistory.Columns.Add("P95ms", 68);
            performanceHistory.Columns.Add("最小ms", 68);
            performanceHistory.Columns.Add("最大ms", 68);
            performanceHistory.Columns.Add("解码ms", 68);
            performanceHistory.Columns.Add("图片", 150);
        }

        private Control CreateStatusBar()
        {
            StatusStrip status = new StatusStrip();
            statusLabel.Spring = true;
            statusLabel.TextAlign = ContentAlignment.MiddleLeft;
            runtimeLabel.TextAlign = ContentAlignment.MiddleRight;
            status.Items.Add(statusLabel);
            status.Items.Add(runtimeLabel);
            return status;
        }

        private void OpenImage(object sender, EventArgs e)
        {
            using (OpenFileDialog dialog = new OpenFileDialog())
            {
                dialog.Filter = "图片|*.jpg;*.jpeg;*.png;*.bmp;*.gif;*.tif;*.tiff|所有文件|*.*";
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                TryLoadImage(dialog.FileName);
            }
        }

        private void OnImageDragEnter(object sender, DragEventArgs e)
        {
            e.Effect = !busy && e.Data.GetDataPresent(DataFormats.FileDrop)
                ? DragDropEffects.Copy
                : DragDropEffects.None;
        }

        private void OnImageDragDrop(object sender, DragEventArgs e)
        {
            if (busy) return;
            string[] paths = e.Data.GetData(DataFormats.FileDrop) as string[];
            if (paths != null && paths.Length > 0) TryLoadImage(paths[0]);
        }

        private void TryLoadImage(string path)
        {
            try
            {
                LoadImage(path);
            }
            catch (Exception ex)
            {
                ShowFailure("图片加载失败", ex);
            }
        }

        private void LoadImage(string path)
        {
            Bitmap nextImage;
            using (FileStream stream = new FileStream(path, FileMode.Open,
                FileAccess.Read, FileShare.ReadWrite))
            using (Image loaded = Image.FromStream(stream, true, true))
            {
                NativeOcr.ValidateImageDimensions(loaded.Width, loaded.Height, SelectedMaxImagePixels);
                nextImage = new Bitmap(loaded);
            }

            DisposeImages();
            originalImage = nextImage;
            annotatedImage = new Bitmap(originalImage);
            picture.Image = annotatedImage;
            imagePath = path;
            ClearLastExport();
            output.Clear();
            statusLabel.Text = "已选择: " + path + " | " + originalImage.Width + "x" +
                originalImage.Height;
            UpdateImageMemoryHint();
        }

        private void BrowseModelDirectory(object sender, EventArgs e)
        {
            using (FolderBrowserDialog dialog = new FolderBrowserDialog())
            {
                dialog.Description = "选择包含 det/cls/rec（ONNX 或 LWM）和 ppocr_keys.txt 的目录";
                if (Directory.Exists(modelDirectoryInput.Text))
                    dialog.SelectedPath = modelDirectoryInput.Text;
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                modelDirectoryInput.Text = dialog.SelectedPath;
                ReleaseEngine();
                statusLabel.Text = "模型目录已更改，请重新初始化";
            }
        }

        private void InitializeEngine(object sender, EventArgs e)
        {
            try
            {
                SetBusy(true);
                double milliseconds = EnsureEngine();
                statusLabel.Text = "模型初始化成功 | 工作器=" + engine.WorkerCount +
                    " | CLS=" + (engineUsesClassifier ? "开" : "关") +
                    " | " + milliseconds.ToString("F1") + " ms";
            }
            catch (Exception ex)
            {
                ShowFailure("模型初始化失败", ex);
            }
            finally
            {
                SetBusy(false);
            }
        }

        private double EnsureEngine()
        {
            string selectedDirectory = Path.GetFullPath(modelDirectoryInput.Text.Trim());
            uint selectedWorkers = (uint)workerCountInput.Value;
            bool selectedClassifier = classifierCheck.Checked;
            ulong selectedMaxImagePixels = SelectedMaxImagePixels;
            if (engine != null && engineUsesClassifier == selectedClassifier &&
                engineWorkerCount == selectedWorkers &&
                engine.MaxImagePixels == selectedMaxImagePixels &&
                String.Equals(engineModelDirectory, selectedDirectory,
                    StringComparison.OrdinalIgnoreCase))
                return 0.0;

            ReleaseEngine();
            string detector = ResolveModel(selectedDirectory, "det");
            string classifier = ResolveModel(selectedDirectory, "cls");
            string recognizer = ResolveModel(selectedDirectory, "rec");
            string dictionary = Path.Combine(selectedDirectory, "ppocr_keys.txt");
            Stopwatch watch = Stopwatch.StartNew();
            engine = new NativeOcr(detector, classifier, recognizer, dictionary,
                selectedClassifier, selectedWorkers, selectedMaxImagePixels);
            watch.Stop();
            engineUsesClassifier = selectedClassifier;
            engineWorkerCount = engine.WorkerCount;
            engineModelDirectory = selectedDirectory;
            UpdateRuntimeStatus();
            return watch.Elapsed.TotalMilliseconds;
        }

        private static string ResolveModel(string directory, string name)
        {
            string onnx = Path.Combine(directory, name + ".onnx");
            return File.Exists(onnx) ? onnx : Path.Combine(directory, name + ".lwm");
        }

        private void StartRecognition(bool performanceTest)
        {
            if (String.IsNullOrEmpty(imagePath) || !File.Exists(imagePath))
            {
                MessageBox.Show(this, "请先选择或拖入图片。", "提示",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }

            ClearLastExport();

            double initializationMilliseconds;
            try
            {
                SetBusy(true);
                initializationMilliseconds = EnsureEngine();
            }
            catch (Exception ex)
            {
                SetBusy(false);
                ShowFailure("模型初始化失败", ex);
                return;
            }

            string selectedPath = imagePath;
            uint warmups = performanceTest ? (uint)warmupCountInput.Value : 0u;
            uint iterations = performanceTest ? (uint)iterationCountInput.Value : 1u;
            uint selectedWorkers = engine.WorkerCount;
            bool selectedClassifier = engineUsesClassifier;
            NativeOcr selectedEngine = engine;
            string allowed = allowedInput.Text;
            string blocked = blockedInput.Text;
            BackgroundWorker worker = new BackgroundWorker();
            worker.DoWork += delegate(object workerSender, DoWorkEventArgs args)
            {
                args.Result = RunRecognitionTest(selectedEngine, selectedPath, warmups, iterations,
                    selectedWorkers, selectedClassifier, allowed, blocked);
            };
            worker.RunWorkerCompleted += delegate(object workerSender,
                RunWorkerCompletedEventArgs args)
            {
                try
                {
                    if (args.Error != null) throw args.Error;
                    RecognitionTestResult result = (RecognitionTestResult)args.Result;
                    ShowResult(result, initializationMilliseconds, performanceTest);
                }
                catch (Exception ex)
                {
                    ShowFailure(performanceTest ? "性能测试失败" : "OCR识别失败", ex);
                }
                finally
                {
                    worker.Dispose();
                    SetBusy(false);
                }
            };
            statusLabel.Text = performanceTest
                ? "正在性能测试：工作器=" + selectedWorkers + "，预热=" + warmups +
                    "，次数=" + iterations + "..."
                : "正在识别...";
            worker.RunWorkerAsync();
        }

        private static RecognitionTestResult RunRecognitionTest(
            NativeOcr selectedEngine, string selectedPath, uint warmups, uint iterations,
            uint selectedWorkers, bool selectedClassifier, string allowed, string blocked)
        {
            Stopwatch watch = Stopwatch.StartNew();
            DecodedBgrImage decoded = NativeOcr.DecodeToBgr(File.ReadAllBytes(selectedPath),
                selectedEngine.MaxImagePixels);
            watch.Stop();

            string expectedSignature = null;
            OcrResponse response = null;
            uint index;
            for (index = 0u; index < warmups; ++index)
            {
                response = selectedEngine.RecognizeDecoded(decoded, allowed, blocked);
                expectedSignature = VerifyStableResult(expectedSignature, response);
            }

            double[] times = new double[(int)iterations];
            for (index = 0u; index < iterations; ++index)
            {
                Stopwatch runWatch = Stopwatch.StartNew();
                response = selectedEngine.RecognizeDecoded(decoded, allowed, blocked);
                runWatch.Stop();
                times[(int)index] = runWatch.Elapsed.TotalMilliseconds;
                expectedSignature = VerifyStableResult(expectedSignature, response);
            }
            response.timing_ms = new TimingInfo();
            response.timing_ms.server_total = times[times.Length - 1];

            RecognitionTestResult result = new RecognitionTestResult();
            result.Response = response;
            result.DecodeMilliseconds = watch.Elapsed.TotalMilliseconds;
            result.OcrMilliseconds = times;
            result.WarmupCount = warmups;
            result.WorkerCount = selectedWorkers;
            result.ClassifierEnabled = selectedClassifier;
            return result;
        }

        private static string VerifyStableResult(string expectedSignature, OcrResponse response)
        {
            string actual = BuildResultSignature(response);
            if (expectedSignature != null && !String.Equals(expectedSignature, actual,
                StringComparison.Ordinal))
                throw new InvalidOperationException("重复识别结果不一致，性能数据已作废");
            return actual;
        }

        private static string BuildResultSignature(OcrResponse response)
        {
            StringBuilder signature = new StringBuilder();
            signature.Append(response.detected_count).Append('|').Append(response.result.Count);
            for (int index = 0; index < response.result.Count; ++index)
            {
                OcrLine line = response.result[index];
                signature.Append('|').Append(line.text).Append('|')
                    .Append(line.x1.ToString("R", CultureInfo.InvariantCulture)).Append(',')
                    .Append(line.y1.ToString("R", CultureInfo.InvariantCulture)).Append(',')
                    .Append(line.x2.ToString("R", CultureInfo.InvariantCulture)).Append(',')
                    .Append(line.y2.ToString("R", CultureInfo.InvariantCulture)).Append(',')
                    .Append(line.x3.ToString("R", CultureInfo.InvariantCulture)).Append(',')
                    .Append(line.y3.ToString("R", CultureInfo.InvariantCulture)).Append(',')
                    .Append(line.x4.ToString("R", CultureInfo.InvariantCulture)).Append(',')
                    .Append(line.y4.ToString("R", CultureInfo.InvariantCulture));
            }
            return signature.ToString();
        }

        private void ShowResult(
            RecognitionTestResult test, double initializationMilliseconds, bool performanceTest)
        {
            Stopwatch renderWatch = Stopwatch.StartNew();
            OcrResponse response = test.Response;
            DrawResult(response);

            double minimum;
            double maximum;
            double mean;
            double p95;
            CalculateStatistics(test.OcrMilliseconds, out minimum, out maximum, out mean, out p95);
            StringBuilder summary = new StringBuilder();
            summary.AppendLine("图片: " + imagePath);
            summary.AppendLine("尺寸: " + response.image_width + " x " + response.image_height);
            summary.AppendLine("原图像素上限: " + engine.MaxImagePixels +
                "；单框裁剪上限仍为1600万像素");
            summary.AppendLine("工作器: " + test.WorkerCount +
                "    方向分类: " + (test.ClassifierEnabled ? "开启" : "关闭"));
            if (initializationMilliseconds > 0.0)
                summary.AppendLine("模型初始化: " + initializationMilliseconds.ToString("F1") +
                    " ms");
            summary.AppendLine("图片解码: " + test.DecodeMilliseconds.ToString("F1") + " ms");
            summary.AppendLine("OCR次数: " + test.OcrMilliseconds.Length +
                "    预热次数: " + test.WarmupCount);
            summary.AppendLine("OCR耗时: 平均 " + mean.ToString("F1") +
                " ms | P95 " + p95.ToString("F1") +
                " ms | 最小 " + minimum.ToString("F1") +
                " ms | 最大 " + maximum.ToString("F1") + " ms");
            summary.AppendLine("结果数: " + response.result.Count +
                "    检测数: " + response.detected_count);
            summary.AppendLine(new String('-', 64));
            for (int index = 0; index < response.result.Count; ++index)
            {
                OcrLine line = response.result[index];
                summary.AppendLine((index + 1) + ". " + line.text +
                    "  [rec=" + line.score.ToString("F3") +
                    ", det=" + line.det_score.ToString("F3") +
                    ", cls=" + line.cls_score.ToString("F3") +
                    ", rot=" + line.rotation + "]");
            }
            JavaScriptSerializer serializer = new JavaScriptSerializer();
            serializer.MaxJsonLength = Int32.MaxValue;
            output.Text = summary + Environment.NewLine + "完整JSON" + Environment.NewLine +
                serializer.Serialize(response);

            if (performanceTest) AddPerformanceRecord(test, minimum, maximum, mean, p95);
            renderWatch.Stop();
            double exportElapsedMilliseconds = test.DecodeMilliseconds +
                test.OcrMilliseconds[test.OcrMilliseconds.Length - 1] +
                renderWatch.Elapsed.TotalMilliseconds;
            lastExport = OcrResultExporter.Create(imagePath, response,
                test.ClassifierEnabled, exportElapsedMilliseconds);
            statusLabel.Text = (performanceTest ? "性能测试完成" : "识别成功") +
                " | 工作器=" + test.WorkerCount + " | " + response.result.Count +
                " 行 | 平均 " + mean.ToString("F1") + " ms";
        }

        private void DrawResult(OcrResponse response)
        {
            if (annotatedImage != null) annotatedImage.Dispose();
            annotatedImage = new Bitmap(originalImage);
            using (Graphics graphics = Graphics.FromImage(annotatedImage))
            using (Pen pen = new Pen(Color.Red, 2F))
            using (Brush labelBrush = new SolidBrush(Color.FromArgb(230, Color.Red)))
            {
                graphics.SmoothingMode = SmoothingMode.AntiAlias;
                for (int index = 0; index < response.result.Count; ++index)
                {
                    OcrLine line = response.result[index];
                    PointF[] points = new PointF[] {
                        new PointF(line.x1, line.y1), new PointF(line.x2, line.y2),
                        new PointF(line.x3, line.y3), new PointF(line.x4, line.y4) };
                    graphics.DrawPolygon(pen, points);
                    graphics.DrawString((index + 1).ToString(), Font, labelBrush,
                        Math.Max(0F, line.x1), Math.Max(0F, line.y1 - 16F));
                }
            }
            picture.Image = annotatedImage;
        }

        private static void CalculateStatistics(double[] values, out double minimum,
            out double maximum, out double mean, out double p95)
        {
            double sum = 0.0;
            minimum = Double.MaxValue;
            maximum = Double.MinValue;
            for (int index = 0; index < values.Length; ++index)
            {
                double value = values[index];
                sum += value;
                if (value < minimum) minimum = value;
                if (value > maximum) maximum = value;
            }
            mean = sum / values.Length;
            double[] sorted = (double[])values.Clone();
            Array.Sort(sorted);
            int p95Index = (int)Math.Ceiling(sorted.Length * 0.95) - 1;
            p95 = sorted[Math.Max(0, p95Index)];
        }

        private void AddPerformanceRecord(RecognitionTestResult test, double minimum,
            double maximum, double mean, double p95)
        {
            string[] values = new string[] {
                DateTime.Now.ToString("HH:mm:ss"),
                IntPtr.Size == 8 ? "x64" : "x86",
                test.WorkerCount.ToString(),
                test.ClassifierEnabled ? "开" : "关",
                test.Response.result.Count.ToString(),
                test.WarmupCount + "/" + test.OcrMilliseconds.Length,
                mean.ToString("F1"),
                p95.ToString("F1"),
                minimum.ToString("F1"),
                maximum.ToString("F1"),
                test.DecodeMilliseconds.ToString("F1"),
                Path.GetFileName(imagePath)
            };
            performanceHistory.Items.Insert(0, new ListViewItem(values));
        }

        private void CopyResult(object sender, EventArgs e)
        {
            if (lastExport == null) return;
            try
            {
                if (lastExport.PlainText.Length == 0)
                {
                    statusLabel.Text = "识别结果为空，没有可复制的文本";
                    return;
                }
                Clipboard.SetText(lastExport.PlainText);
                statusLabel.Text = "已复制 " + lastExport.LineCount + " 行识别文本";
            }
            catch (Exception ex)
            {
                ShowExportFailure("复制失败", ex);
            }
        }

        private void ExportTxt(object sender, EventArgs e)
        {
            if (lastExport == null) return;
            string content = lastExport.PlainText.Length == 0
                ? String.Empty
                : lastExport.PlainText + Environment.NewLine;
            SaveExport("txt", "文本文件|*.txt|所有文件|*.*", content, "TXT");
        }

        private void ExportJson(object sender, EventArgs e)
        {
            if (lastExport == null) return;
            SaveExport("json", "JSON 文件|*.json|所有文件|*.*",
                lastExport.Json, "JSON");
        }

        private void SaveExport(string extension, string filter, string content, string label)
        {
            try
            {
                using (SaveFileDialog dialog = new SaveFileDialog())
                {
                    dialog.AddExtension = true;
                    dialog.DefaultExt = extension;
                    dialog.Filter = filter;
                    dialog.FileName = lastExport.BaseName + "." + extension;
                    dialog.RestoreDirectory = true;
                    if (dialog.ShowDialog(this) != DialogResult.OK) return;
                    File.WriteAllText(dialog.FileName, content, new UTF8Encoding(false));
                    statusLabel.Text = "已导出 " + lastExport.LineCount + " 行 " + label +
                        "：" + dialog.FileName;
                }
            }
            catch (Exception ex)
            {
                ShowExportFailure("导出 " + label + " 失败", ex);
            }
        }

        private void ClearLastExport()
        {
            lastExport = null;
            UpdateExportButtons();
        }

        private void UpdateExportButtons()
        {
            bool enabled = !busy && lastExport != null;
            copyButton.Enabled = enabled;
            exportTxtButton.Enabled = enabled;
            exportJsonButton.Enabled = enabled;
        }

        private void ShowExportFailure(string title, Exception error)
        {
            statusLabel.Text = title + ": " + error.Message;
            MessageBox.Show(this, error.Message, title,
                MessageBoxButtons.OK, MessageBoxIcon.Error);
        }

        private void ShowFailure(string title, Exception error)
        {
            output.Text = error.ToString();
            statusLabel.Text = title + ": " + error.Message;
            MessageBox.Show(this, error.Message, title,
                MessageBoxButtons.OK, MessageBoxIcon.Error);
        }

        private void OpenLayout(object sender, EventArgs e)
        {
            if (String.IsNullOrEmpty(imagePath) || !File.Exists(imagePath))
            {
                MessageBox.Show(this, "请先选择或拖入图片。", "版面分析",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            using (DocumentLayoutForm view = new DocumentLayoutForm(
                imagePath, modelDirectoryInput.Text, SelectedMaxImagePixels))
                view.ShowDialog(this);
        }

        private void SetBusy(bool value)
        {
            busy = value;
            openButton.Enabled = !value;
            initializeButton.Enabled = !value;
            recognizeButton.Enabled = !value;
            benchmarkButton.Enabled = !value;
            releaseButton.Enabled = !value;
            classifierCheck.Enabled = !value;
            workerCountInput.Enabled = !value;
            warmupCountInput.Enabled = !value;
            iterationCountInput.Enabled = !value;
            maxImageMegapixelsInput.Enabled = !value;
            modelDirectoryInput.Enabled = !value;
            browseModelsButton.Enabled = !value;
            allowedInput.Enabled = blockedInput.Enabled = digitsButton.Enabled = layoutButton.Enabled = !value;
            UpdateExportButtons();
            UseWaitCursor = value;
        }

        private void ReleaseEngine()
        {
            if (engine != null)
            {
                engine.Dispose();
                engine = null;
            }
            engineWorkerCount = 0u;
            engineModelDirectory = null;
            UpdateRuntimeStatus();
        }

        private void UpdateRuntimeStatus()
        {
            string expectedPath = Path.Combine(Application.StartupPath, "lw_ppocr_c.dll");
            string dllState = File.Exists(expectedPath) ? expectedPath : "等待加载: " + expectedPath;
            IntPtr module = NativeMethods.GetModuleHandle("lw_ppocr_c.dll");
            if (module != IntPtr.Zero)
            {
                StringBuilder loadedPath = new StringBuilder(1024);
                if (NativeMethods.GetModuleFileName(module, loadedPath, loadedPath.Capacity) > 0u)
                    dllState = loadedPath.ToString();
            }
            runtimeLabel.Text = (IntPtr.Size == 8 ? "x64" : "x86") + " | DLL: " + dllState;
        }

        private void DisposeImages()
        {
            picture.Image = null;
            if (annotatedImage != null)
            {
                annotatedImage.Dispose();
                annotatedImage = null;
            }
            if (originalImage != null)
            {
                originalImage.Dispose();
                originalImage = null;
            }
        }

        private void DisposeRuntimeObjects()
        {
            ReleaseEngine();
            DisposeImages();
        }
    }
}
