Put the two files from `dashboard_weights.zip` (made by the Kaggle notebook) here:

    weights/dpmv_main_A15_fp16.pt   (~200 MB, main model, fp16)
    weights/router.pt               (~9 MB, router)

They are ignored by git. For a public demo, upload them to a Hugging Face model repo and set
the `HF_WEIGHTS_REPO` variable instead (see the main README).
