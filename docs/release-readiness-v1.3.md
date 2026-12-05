# v1.3 release readiness / 发布准备清单

- Run the stable metadata gate for 1.3.0.
- Verify the reviewed commit passes native Windows/Linux CI, including the
  document fixtures and the existing ABI and package tests.
- Build the source WinForms document demo and run the layout, table, unwarp,
  orientation, multilingual, and seal samples.
- Verify DocLayoutV3 is available through Git LFS and the release notes identify
  the source-built document demo separately from the existing portable package.
- Check the annotated tag points to the reviewed commit. After the release
  workflow runs, verify the generated asset manifest and checksums.

```powershell
python tools/check_release_readiness.py --mode stable --version 1.3.0
git tag --list v1.3.0
git ls-remote --tags origin refs/tags/v1.3.0
git tag -a v1.3.0 -m "lw.PPOCR.C v1.3.0: native document processing and multilingual OCR"
git show --no-patch v1.3.0
git push origin v1.3.0
```

[Release notes / 发布说明](release-notes-v1.3.0.md)
