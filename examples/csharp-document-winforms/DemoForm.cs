using System.Globalization;
using System.Text.RegularExpressions;

namespace DocumentDemo;

internal sealed class DemoForm : Form
{
    private readonly DocumentEngine engine;
    private readonly ComboBox mode = new() { DropDownStyle = ComboBoxStyle.DropDownList, Width = 135 };
    private readonly ComboBox language = new() { DropDownStyle = ComboBoxStyle.DropDownList, Width = 135 };
    private readonly CheckBox orientation = new() { Text = "整页扶正", AutoSize = true };
    private readonly TextBox allowed = new() { PlaceholderText = "字符白名单", AccessibleName = "字符白名单", Width = 135 };
    private readonly TextBox blocked = new() { PlaceholderText = "字符黑名单", AccessibleName = "字符黑名单", Width = 135 };
    private readonly Label cropLabel = new() { Text = "矫正区域（0 为整页）", AutoSize = true };
    private readonly NumericUpDown cropIndex = new() { Maximum = 300, Width = 62, AccessibleName = "待矫正区域序号" };
    private readonly Button open = new() { Text = "打开图片", AutoSize = true };
    private readonly Button sample = new() { Text = "加载样图", AutoSize = true };
    private readonly Button run = new() { Text = "运行", AutoSize = true };
    private readonly Button copy = new() { Text = "复制结果", AutoSize = true };
    private readonly Button save = new() { Text = "保存 HTML", AutoSize = true };
    private readonly PictureBox preview = new() { Dock = DockStyle.Fill, SizeMode = PictureBoxSizeMode.Zoom,
        BackColor = Color.FromArgb(239, 242, 246), AllowDrop = true };
    private readonly RichTextBox results = new() { Dock = DockStyle.Fill, ReadOnly = true, BackColor = Color.White,
        DetectUrls = false, WordWrap = true, BorderStyle = BorderStyle.None };
    private readonly ToolStripStatusLabel status = new();
    private readonly List<PointF[]> overlays = new();
    private Bitmap? source;
    private Bitmap? processed;
    private string? html;
    private bool busy;

    internal DemoForm(DocumentEngine engine)
    {
        this.engine = engine;
        Text = "lw.PPOCR.C 文档工具";
        Font = new Font("Microsoft YaHei UI", 10);
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(1150, 740);
        MinimumSize = new Size(900, 500);
        BackColor = Color.White;
        mode.Items.AddRange(new object[] { "完整 OCR", "整页方向", "版面分析 V3", "表格分类", "表格转 HTML", "展平并识别", "印章识别", "版面分析 V4" });
        language.Items.AddRange(new object[] { "Tiny", "en", "latin", "korean", "arabic", "cyrillic", "eslav", "el", "devanagari", "ta", "te", "th" });
        mode.SelectedIndex = language.SelectedIndex = 0;
        var bar = new FlowLayoutPanel { AutoSize = true, Dock = DockStyle.Top, Padding = new Padding(10),
            BackColor = Color.FromArgb(246, 248, 251) };
        bar.Controls.AddRange(new Control[] { open, sample, mode, language, orientation, allowed, blocked, cropLabel, cropIndex, run, copy, save });
        var split = new SplitContainer { Dock = DockStyle.Fill, Size = ClientSize, SplitterDistance = 685 };
        split.Panel1.Controls.Add(preview);
        split.Panel2.Padding = new Padding(12);
        split.Panel2.Controls.Add(results);
        var footer = new StatusStrip();
        footer.Items.Add(status);
        Controls.Add(split);
        Controls.Add(bar);
        Controls.Add(footer);
        status.Text = "打开或拖入一张图片";
        open.Click += (_, _) =>
        {
            using var dialog = new OpenFileDialog { Filter = "图片|*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff|所有文件|*.*" };
            if (dialog.ShowDialog(this) == DialogResult.OK) LoadImage(dialog.FileName);
        };
        sample.Click += (_, _) =>
        {
            try { LoadImage(engine.Sample((DocumentMode)mode.SelectedIndex)); }
            catch (Exception error) { status.Text = error.Message; }
        };
        run.Click += async (_, _) => await RunAsync();
        copy.Click += (_, _) => { if (results.TextLength > 0) Clipboard.SetText(results.Text); };
        save.Click += (_, _) =>
        {
            using var dialog = new SaveFileDialog { Filter = "HTML|*.html", FileName = "ocr-table.html" };
            if (html != null && dialog.ShowDialog(this) == DialogResult.OK)
                File.WriteAllText(dialog.FileName, "<!doctype html><meta charset=utf-8>" +
                    "<style>table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:8px}</style>" + html);
        };
        mode.SelectedIndexChanged += (_, _) => RefreshControls();
        preview.DragEnter += (_, e) =>
            e.Effect = !busy && e.Data?.GetDataPresent(DataFormats.FileDrop) == true ? DragDropEffects.Copy : DragDropEffects.None;
        preview.DragDrop += (_, e) =>
        {
            if (!busy && e.Data?.GetData(DataFormats.FileDrop) is string[] files && files.Length > 0)
                LoadImage(files[0]);
        };
        preview.Paint += (_, e) => DrawOverlays(e.Graphics);
        FormClosing += (_, e) => { if (busy) e.Cancel = true; };
        FormClosed += (_, _) => { processed?.Dispose(); source?.Dispose(); };
        RefreshControls();
    }

    private void LoadImage(string path)
    {
        try
        {
            using var input = Image.FromFile(path);
            if ((long)input.Width * input.Height > 40000000)
                throw new InvalidOperationException("此体验工具最多打开 4000 万像素的图片。");
            var replacement = new Bitmap(input);
            preview.Image = replacement;
            processed?.Dispose();
            source?.Dispose();
            processed = null;
            source = replacement;
            overlays.Clear();
            html = null;
            results.Clear();
            status.Text = $"{Path.GetFileName(path)}   {source.Width} × {source.Height}";
            RefreshControls();
        }
        catch (Exception error) { status.Text = error.Message; }
    }

    private void RefreshControls()
    {
        var selected = (DocumentMode)mode.SelectedIndex;
        mode.Enabled = open.Enabled = sample.Enabled = !busy;
        bool hasRecognition = selected is DocumentMode.Ocr or DocumentMode.Table or DocumentMode.Unwarp or DocumentMode.Seal;
        language.Enabled = allowed.Enabled = blocked.Enabled = !busy && hasRecognition;
        allowed.Visible = blocked.Visible = hasRecognition;
        cropLabel.Visible = cropIndex.Visible = selected == DocumentMode.LayoutV4;
        cropIndex.Enabled = !busy;
        orientation.Enabled = !busy && selected == DocumentMode.Ocr;
        run.Enabled = source != null && !busy;
        save.Enabled = html != null && !busy;
    }

    private async Task RunAsync()
    {
        if (source == null || busy) return;
        busy = true;
        html = null;
        overlays.Clear();
        preview.Image = source;
        processed?.Dispose();
        processed = null;
        results.Clear();
        status.Text = "正在运行模型…";
        RefreshControls();
        using Bitmap input = new(source);
        var selected = (DocumentMode)mode.SelectedIndex;
        string rec = (string)language.SelectedItem!;
        bool rotate = orientation.Checked;
        string allowList = allowed.Text, blockList = blocked.Text;
        int crop = (int)cropIndex.Value;
        var timer = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            DemoResult result = await Task.Run(() => engine.RunAsync(input, selected, rec, rotate, allowList, blockList, crop));
            results.Text = result.Text;
            html = result.Html;
            processed = result.Preview;
            preview.Image = processed ?? source;
            foreach (string line in (selected == DocumentMode.LayoutV4 && crop > 0 ? Array.Empty<string>() : result.Text.Split('\n')))
            {
                MatchCollection matches = Regex.Matches(line, @"\((-?[0-9.]+),(-?[0-9.]+)\)");
                if (matches.Count >= 3 && (line.Contains(" polygon=[") || line.Contains(" rec=")))
                    overlays.Add(matches.Select(m => new PointF(float.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture),
                        float.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture))).ToArray());
            }
            preview.Invalidate();
            status.Text = $"完成   {timer.Elapsed.TotalMilliseconds:F0} ms";
        }
        catch (Exception error)
        {
            results.Text = error.Message;
            status.Text = "运行失败";
        }
        finally { busy = false; RefreshControls(); }
    }

    private void DrawOverlays(Graphics graphics)
    {
        if (preview.Image is not Image image || overlays.Count == 0) return;
        float scale = Math.Min((float)preview.Width / image.Width, (float)preview.Height / image.Height);
        float left = (preview.Width - image.Width * scale) / 2;
        float top = (preview.Height - image.Height * scale) / 2;
        using var pen = new Pen(Color.FromArgb(25, 108, 222), 2);
        foreach (PointF[] polygon in overlays)
            graphics.DrawPolygon(pen, polygon.Select(p => new PointF(left + p.X * scale, top + p.Y * scale)).ToArray());
    }
}
