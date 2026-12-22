AgriScan AI — Vercel dependency-resolution fix

Root cause
- Vercel used Python 3.12 because no correctly named .python-version file was at repository root.
- The actual build failure is uv's universal resolver evaluating the Windows-only conditional dependency tensorflow-intel==2.19.0 from tensorflow-cpu==2.19.0.
- The Linux x86_64 TensorFlow CPU 2.19.0 wheel exists for CPython 3.12.

Fix
1. Add .python-version at repository root. Its exact contents must be: 3.12
2. Add pyproject.toml at repository root with the included project dependencies and tool.uv.environments limited to Linux x86_64.
3. Keep app.py, requirements.txt, model, labels and vercel.json unchanged.
4. Commit both new files to main, then redeploy in Vercel.

Why Linux x86_64
Vercel's build log identifies an x86_64 Linux build environment. Restricting uv's resolution platforms prevents it from requiring the unavailable Windows-only tensorflow-intel 2.19.0 package while resolving the Linux deployment.

Important
- Do not pin Python 3.11 for this Vercel deployment. Current Vercel Python Functions support 3.12+; this model dependency has a CPython 3.12 Linux wheel.
- This fixes dependency resolution only. It does not prove the TensorFlow model loads or makes predictions in the deployed function. After deployment, test /api/health and a real leaf image.
- Keep the Render service running until inference and persistence have passed live tests.
