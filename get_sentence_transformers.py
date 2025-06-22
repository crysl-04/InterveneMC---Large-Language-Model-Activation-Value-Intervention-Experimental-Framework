from huggingface_hub import snapshot_download

def download_model_custom_path():
    model_name = "sentence-transformers/paraphrase-MiniLM-L6-v2"
    cache_dir = "./sentence_transformers/paraphrase-MiniLM-L6-v2"
    print(f"开始下载模型到 {cache_dir}")
    snapshot_download(repo_id=model_name, cache_dir=cache_dir)
    print("模型下载完成。")

if __name__ == "__main__":
    download_model_custom_path()