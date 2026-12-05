# YouTube AI Assistant

This project has two ways to run:

- **Vercel:** a FastAPI app with a browser-based UI, hosted Ollama-compatible
  model endpoint, and Supabase pgvector storage.
- **Local:** the original Streamlit UI with local Ollama and ChromaDB.

## Public demo

Open [the Vercel demo](https://youtube-rag-chatbot-drab.vercel.app/) and select
**Try sample demo**. It uses a built-in sample transcript and prewritten
responses, so it works without configuring Ollama or Supabase. It demonstrates
the interface only; live video indexing requires the hosted services described
below.

## Deploy to Vercel

Vercel cannot reach Ollama running on your computer, and its function
filesystem is not persistent. The deployed app therefore requires an
Ollama-compatible endpoint reachable over HTTPS and a Supabase project.
YouTube may block transcript requests from Vercel's cloud IPs. If automatic
retrieval fails, open the video on YouTube, choose **Show transcript**, and
paste the transcript into the optional field in the app. Pasted transcripts
are indexed without timestamp metadata. Avoid using account cookies or proxy
services to bypass YouTube's restrictions.

1. Create a Supabase project and run [`supabase/schema.sql`](supabase/schema.sql)
   in its SQL editor.
2. Deploy this repository as a Vercel project. Vercel detects the FastAPI
   entrypoint in `app.py`.
3. Add these environment variables in the Vercel project settings:

   | Variable | Required | Description |
   | --- | --- | --- |
   | `OLLAMA_BASE_URL` | Yes | Public base URL of the hosted Ollama-compatible service; do not include `/api` |
   | `OLLAMA_API_KEY` | No | Bearer token if the model endpoint requires authentication |
   | `OLLAMA_LLM_MODEL` | No | Chat model name; defaults to `qwen2.5:1.5b` |
   | `OLLAMA_EMBEDDING_MODEL` | No | Embedding model name; defaults to `nomic-embed-text:latest` |
   | `OLLAMA_NUM_CTX` | No | Context window; defaults to `2048` |
   | `OLLAMA_NUM_PREDICT` | No | Maximum generated tokens; defaults to `400` |
   | `SUPABASE_URL` | Yes | Supabase project URL |
   | `SUPABASE_SERVICE_ROLE_KEY` | Yes | Supabase service-role key; keep it in Vercel settings and never expose it in browser code |
   | `EMBEDDING_DIMENSION` | No | Embedding size; defaults to `768` and must match both the model and SQL schema |

4. Redeploy after setting the variables. Open `/api/health` on the deployed
   domain to confirm the function is responding.

The provided SQL schema uses 768-dimensional vectors for
`nomic-embed-text:latest`. If using another embedding model, set
`EMBEDDING_DIMENSION` to that model's output size and change both `vector(768)`
declarations in the SQL before running it.

Indexing a long video can take longer than Vercel's default function duration.
The deployment requests a 300-second maximum; make sure the Vercel plan and
function settings for your project allow it. The API limits indexing to 500
transcript chunks per video.

The API does not include user authentication. Add authentication or suitable
rate limits before making the deployment available to the public; callers can
otherwise use your configured model endpoint and Supabase project.

Copy [`.env.example`](.env.example) as a reference for local configuration.
Never commit `.env` or paste the Supabase service-role key into frontend code.

## Run the original Streamlit app locally

Install the local UI and Chroma dependencies, then run:

```powershell
py -m pip install -r requirements-local.txt
streamlit run streamlit_app.py
```

The local version still expects Ollama and its models to be running on your
computer.
