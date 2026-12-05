namespace DocumentDemo;

internal static class Program
{
    [STAThread]
    private static void Main(string[] args)
    {
        ApplicationConfiguration.Initialize();
        if (args.Length != 2)
        {
            MessageBox.Show("用法：DocumentDemo <仓库目录> <原生 Release 输出目录>", "OCR 文档工具");
            return;
        }
        try
        {
            Application.Run(new DemoForm(new DocumentEngine(args[0], args[1])));
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "OCR 文档工具", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }
}
