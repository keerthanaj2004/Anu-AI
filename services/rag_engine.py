import httpx
import logging
import json

logger = logging.getLogger("video_to_knowledge.rag_engine")

class RAGEngine:
    def __init__(self, ollama_url: str = "http://localhost:11434/api/generate", model: str = "mistral"):
        self.ollama_url = ollama_url
        self.model = model

    async def query(self, question: str, collection, embedder):
        """
        Perform RAG: Retrieve context from ChromaDB and stream answer via Ollama.
        Yields tokens for StreamingResponse.
        First yielded chunk is a JSON string containing the sources.
        """
        try:
            # 1. Detect if it's a simple greeting or conversation
            greetings = ["hi", "hello", "hey", "greetings", "good morning", "good afternoon", "good evening", "how are you", "who are you"]
            is_greeting = any(word in question.lower().split() for word in greetings) or len(question.strip()) < 3

            # 2. Embed the question
            question_embedding = embedder.embed(question).tolist()

            # 3. Retrieve top 5 relevant chunks
            results = collection.query(
                query_embeddings=[question_embedding],
                n_results=5
            )

            # Check if we have results and if they are relevant enough
            has_results = results["documents"] and results["documents"][0]
            top_distance = results["distances"][0][0] if has_results and results["distances"] else 2.0
            
            # If it's a greeting and no high-quality match, just be conversational
            if is_greeting and (not has_results or top_distance > 0.6):
                yield json.dumps({"answer": "Hello! I'm your Video-to-Knowledge Assistant. Feel free to ask any specific questions about the videos you've uploaded.", "sources": []}) + "\n"
                return

            if not has_results or top_distance > 0.8:
                yield json.dumps({"answer": "The uploaded video does not contain information specifically about that.", "sources": []}) + "\n"
                return

            context_texts = results["documents"][0]
            metadatas = results["metadatas"][0]
            ids = results["ids"][0]

            context_block = "\n\n".join([f"[Source {i+1}]: {text}" for i, text in enumerate(context_texts)])

            # Formatting sources for the frontend
            sources = []
            for i in range(len(context_texts)):
                sources.append({
                    "chunk_id": ids[i],
                    "filename": metadatas[i].get("filename"),
                    "timestamp": metadatas[i].get("start_time"),
                    "text": context_texts[i]
                })

            # Send metadata (sources) first as a single JSON line
            yield json.dumps({"sources": sources}) + "\n"

            # 3. Construct the prompt
            prompt = f"""
            You are a Video-to-Knowledge Assistant. Use the provided context to answer the user's question.
            
            STRICT RULES:
            - Answer ONLY using the provided context.
            - If the context does not contain enough information, say: "The uploaded video does not contain this information."
            - Do not use outside knowledge.
            - Keep the answer concise and professional.

            CONTEXT FROM VIDEO TRANSCRIPT:
            {context_block}

            USER QUESTION:
            {question}

            ANSWER:
            """

            # 4. Stream from Ollama
            logger.info(f"Querying Ollama with context size: {len(context_block)} chars (Streaming mode)")
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream("POST", self.ollama_url, json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": True
                }) as response:
                    
                    if response.status_code != 200:
                        yield f"Error: Ollama API returned {response.status_code}\n"
                        return

                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                            token = chunk.get("response", "")
                            if token:
                                yield token
                            if chunk.get("done"):
                                break
                        except json.JSONDecodeError:
                            continue

        except httpx.ConnectError:
            yield "Error: Could not connect to Ollama. Is it running at http://localhost:11434?\n"
        except httpx.ReadTimeout:
            yield "Error: Ollama request timed out. The context might be too large for local processing.\n"
        except Exception as e:
            logger.error(f"RAG Error: {str(e)}", exc_info=True)
            yield f"An error occurred: {str(e)}\n"


