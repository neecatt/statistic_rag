import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download


class Generator:
    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct"):
        # Use the Hugging Face model name directly
        self.model_name = model_name

        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            device_map="auto",  # Automatically choose device (CPU/GPU)
            torch_dtype="auto"
        )



    def generate(self, prompt, context=None):
        """Generate response from local LLM using transformers."""
        # Add context to the system prompt if provided
        context_instruction = ""
        if context:
            context_instruction = f"\n\nKontekst məlumatları:\n{context}"

        # Format prompt for Qwen 2.5 instruction model
        formatted_prompt = f"""<|im_start|>system
You are a helpful assistant. Always respond in Azerbaijani language only. Answer questions based on the provided context. If you cannot answer from the context, say "Cavab tapa bilmədim".{context_instruction}
<|im_end|>
<|im_start|>user
{prompt}
<|im_end|>
<|im_start|>assistant
"""

        try:
            # Tokenize the input
            inputs = self.tokenizer(formatted_prompt, return_tensors="pt")

            # Move inputs to the model's device (let accelerate handle device placement)
            device = next(self.model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.2,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )

            # Decode the response
            response = self.tokenizer.decode(outputs[0][len(inputs['input_ids'][0]):], skip_special_tokens=True)

            # Clean up the response
            return response.strip()

        except Exception as e:
            print(f"Generation error: {e}")
            return f"Xəta baş verdi: {str(e)}"