#!/bin/sh
# Start a model server with production settings on port 11500. The normal Ollama service stays unchanged.
# More than 2 slots bring almost no gain here, and each customer waits longer (report of Sprint 4, section 4.2).
export OLLAMA_HOST=127.0.0.1:11500
export OLLAMA_NUM_PARALLEL="${SLOTS:-2}"
export OLLAMA_KEEP_ALIVE=-1        # never unload the models, so that no customer waits for the start
export LLAMA_ARG_CACHE_RAM=256     # MB of RAM for old prompts; the default of 8192 can fill the memory
export OLLAMA_NOPRUNE=1            # do not change the model files of the normal service
MODELS=/usr/share/ollama/.ollama/models
if [ -r "$MODELS/manifests" ]; then export OLLAMA_MODELS="$MODELS"; fi
exec ollama serve
