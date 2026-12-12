# v1.4 release readiness / 发布准备清单

- Confirm the native ABI, version metadata, model packs and SBOM agree.
- Check both layout ONNX files in Git LFS. Verify the portable WinForms ZIP
  with all three OCR models, character filters and V4 region rectification.
- Check the shared model and dictionary lifetime test under concurrent use.
- Push an annotated tag for the reviewed commit. The release workflow builds
  and tests the packages, checks the asset inventory and attests the files.
- Verify the public release, tag target, downloads and SHA-256 records.

```powershell
python tools/check_release_readiness.py --mode stable --version 1.4.0
git tag --list v1.4.0
git ls-remote --tags origin refs/tags/v1.4.0
git tag -a v1.4.0 -m "lw.PPOCR.C v1.4.0 - DocLayoutV4, character filters and faster CPU inference"
git show --no-patch v1.4.0
git push origin v1.4.0
```

[Release notes / 发布说明](release-notes-v1.4.0.md)
