# WinForms 文档与多语言体验工具

此独立的 Windows x64 Demo 通过原生 C Runtime 运行。左侧显示原图或扶正、展平后的图像，右侧显示识别结果和运行状态。支持打开和拖入图片、复制结果及导出表格 HTML。

| 模式 | 推荐输入与输出 |
| --- | --- |
| 完整 OCR | 普通图片。可切换 Tiny 或 11 种 PP-OCRv5 语言，并勾选整页扶正。检测框标在原图。 |
| 整页方向 | 旋转的文档。显示方向、置信度和扶正预览。 |
| 版面分析 V3 | 整页报告。显示区域类别、阅读顺序和轮廓。 |
| 版面分析 V4 | 整页报告或倾斜的照片。显示四边形与阅读顺序，也可按 `index` 预览单个矫正区域。 |
| 表格分类 | 裁剪好的表格。显示有线或无线及置信度。 |
| 表格转 HTML | 裁剪好的表格。识别文字并导出带合并单元格的 HTML。 |
| 展平并识别 | 弯曲文档照片。显示展平图，并在展平坐标上绘制检测框。 |
| 印章识别 | 印章图片。检测并校正文字区域，输出识别文本。 |

## 启动

完整 OCR、表格、展平和印章识别支持填入字符白名单和黑名单。两栏留空时使用常规识别。只读金额时可将白名单设为 `0123456789.`。

需要 .NET 10 SDK、CMake、Visual Studio x64 C/C++ 构建工具。源码构建需要 Python 转换依赖，启动后的表格模式直接加载官方 SLANet_plus ONNX。若刚克隆源码，请先取回 DocLayoutV3 和 V4 的 Git LFS 模型。

在仓库根目录执行：

```powershell
git lfs pull
python -m pip install -r requirements-converter.txt
.\examples\csharp-document-winforms\Start-Demo.ps1 -FetchSamples
```

脚本构建原生 OCR 工具和 WinForms 项目，并将运行文件写到 `build/document-winforms`。`-FetchSamples` 下载固定上游版本的版面、表格、展平和印章样图。已有图片时可以省略该选项。先选模式，再点“加载样图”或“打开图片”，然后点“运行”。

已有原生 Release 构建时，可以复用包含 `lw_ppocr_c.dll`、`lw-ocr-ppm.exe` 和 `lw-detect-ppm.exe` 的目录：

```powershell
.\examples\csharp-document-winforms\Start-Demo.ps1 -NativeDirectory .\build\Release
```

模型与坐标语义见[扩展模型指南](../../models/extensions/README.md)。可按[11 种语言模型对照表](../../models/extensions/multilingual.md)选择识别模型，或查看[印章流程与实测效果](../../models/extensions/README.md#seal-text-detection)。
