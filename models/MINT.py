import torch
import torch.nn as nn

from transformers import (
    BertConfig,
    BertModel,
    BertTokenizer,
)

import transformers
from typing import Optional, Dict, Any, List

from neural_cde_core import (
    NeuralCDEEncoder,
    TwoStreamObservationEncoder,
    NeuralCDEDualDynamics,
)
class MINT(nn.Module):


    def __init__(self, configs):
        super(MINT, self).__init__()
        self.task_name = configs.task_name
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.enc_in = configs.enc_in
        self.llm_model_name = configs.llm_model
        self.llm_dim = configs.llm_dim
        if configs.llm_model == "LLAMA":
            self._init_llama(configs)
        elif configs.llm_model == "GPT2":
            self._init_gpt2(configs)
        elif configs.llm_model == "BERT":
            self._init_bert(configs)
        else:
            raise ValueError(f"Unsupported LLM model: {configs.llm_model}")
        unfreeze_first_n_llm_layers = int(
            getattr(configs, "unfreeze_first_n_llm_layers", 0)
        )
        trainable_prefixes = []
        for layer_idx in range(unfreeze_first_n_llm_layers):
            trainable_prefixes.extend(
                [
                    f"encoder.layer.{layer_idx}",  # BERT
                    f"h.{layer_idx}",  # GPT2
                    f"layers.{layer_idx}",  # LLaMA
                ]
            )

        for name, param in self.llm_model.named_parameters():
            param.requires_grad = any(prefix in name for prefix in trainable_prefixes)           

        self.mapping_layer = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, self.llm_dim),
        )

        for module in self.mapping_layer.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        if self.task_name == "classification":
            
            self.num_classes = getattr(configs, "num_classes", 13)  # PHQ-4: 0-12
            self.classifier = nn.Sequential(
                nn.Linear(self.llm_dim, configs.d_ff),
                nn.ReLU(),
                nn.Dropout(configs.dropout),
                nn.Linear(configs.d_ff, self.num_classes),
            )
            for module in self.classifier.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_normal_(module.weight, gain=1.0)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        elif self.task_name == "regression":
            self.regressor = nn.Sequential(
                nn.Linear(self.llm_dim, configs.d_ff),
                nn.ReLU(),
                nn.Dropout(configs.dropout),
                nn.Linear(configs.d_ff, 1),
            )
            
        else:

            self.output_projection = nn.Linear(self.llm_dim, configs.c_out)
            nn.init.xavier_normal_(self.output_projection.weight, gain=1.0)
            if self.output_projection.bias is not None:
                nn.init.zeros_(self.output_projection.bias)
        self.missing_head = nn.Linear(self.llm_dim, self.enc_in)
        nn.init.xavier_normal_(self.missing_head.weight, gain=1.0)
        if self.missing_head.bias is not None:
            nn.init.zeros_(self.missing_head.bias)

        self.mask_token_proj = nn.Linear(1, self.llm_dim)
        nn.init.xavier_normal_(self.mask_token_proj.weight, gain=1.0)
        if self.mask_token_proj.bias is not None:
            nn.init.zeros_(self.mask_token_proj.bias)
        self.mechanism_head = nn.Linear(self.llm_dim, 3)
        nn.init.xavier_normal_(self.mechanism_head.weight, gain=1.0)
        if self.mechanism_head.bias is not None:
            nn.init.zeros_(self.mechanism_head.bias)

        self.mech_to_score = nn.Linear(3, 1, bias=False)
        nn.init.xavier_normal_(self.mech_to_score.weight, gain=1.0)

        self.psych_mechanism_names = [
            "withdrawal_index",
            "engagement_decay",
            "rhythm_fragmentation",
        ]

        self.use_dynamic_prompt = getattr(configs, "use_dynamic_prompt", True)
        self.prompt_task = getattr(configs, "prompt_task", "phq4")

        if self.use_explanation_generation:
            self.vocab_size = self.tokenizer.vocab_size
            self.pad_token_id = (
                self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
            )
            self.dec_hidden = getattr(configs, "dec_hidden", self.llm_dim)
            self.explanation_decoder = nn.TransformerDecoder(
                nn.TransformerDecoderLayer(
                    d_model=self.llm_dim,
                    nhead=8,
                    dim_feedforward=1024,
                    dropout=configs.dropout,
                    batch_first=True,
                ),
                num_layers=2,
            )

            self.explanation_embed = nn.Embedding(self.vocab_size, self.llm_dim)
            self.explanation_head = nn.Linear(self.llm_dim, self.vocab_size)
            self.max_explanation_len = getattr(configs, "max_explanation_len", 128)
   
    def _init_bert(self, configs):
        model_name = "BERT_config"
        print(f"Loading BERT model from local cache: {model_name}")
        self.bert_config = BertConfig.from_pretrained(model_name, local_files_only=True)
        self.bert_config.num_hidden_layers = configs.llm_layers
        self.bert_config.output_attentions = True
        self.bert_config.output_hidden_states = True
        self.llm_model = BertModel.from_pretrained(
            model_name, config=self.bert_config, local_files_only=True
        )

        self.tokenizer = BertTokenizer.from_pretrained(
            model_name, local_files_only=True
        )
        print(f"✓ BERT model loaded successfully from local cache")

    def _mask_to_tokens(self, mask: torch.Tensor) -> List[str]:
        miss_ratio = 1.0 - mask.float().mean(dim=2)  # [B, L]
        token_texts: List[str] = []
        for b in range(miss_ratio.shape[0]):
            day_tokens = []
            for v in miss_ratio[b]:
                value = float(v.item())
                if value < 0.1:
                    day_tokens.append("M0")
                elif value < 0.3:
                    day_tokens.append("M1")
                elif value < 0.6:
                    day_tokens.append("M2")
                else:
                    day_tokens.append("M3")
            token_texts.append(" ".join(day_tokens))
        return token_texts

    def analyze_mask_attention(
        self, attentions, prompt_len: int, seq_len: int
    ) -> Dict[str, float]:
        if attentions is None or len(attentions) == 0:
            return {"mask_to_ts_attention": 0.0, "value_to_ts_attention": 0.0}

        att_last = attentions[-1]
        if att_last is None:
            return {"mask_to_ts_attention": 0.0, "value_to_ts_attention": 0.0}
        total_len = att_last.shape[-1]
        ts_start = max(0, total_len - seq_len)
        ts_queries = att_last[:, :, ts_start:, :]  # [B, H, Seq, Total]
        mask_prompt_start = prompt_len // 2
        mask_prompt_end = prompt_len

        if mask_prompt_end <= mask_prompt_start:
            return {"mask_to_ts_attention": 0.0, "value_to_ts_attention": 0.0}

        mask_attention = ts_queries[:, :, :, mask_prompt_start:mask_prompt_end].mean()
        value_attention = ts_queries[:, :, :, :mask_prompt_start].mean()

        return {
            "mask_to_ts_attention": float(mask_attention.detach().item()),
            "value_to_ts_attention": float(value_attention.detach().item()),
        }

    def forward(
        self,
        x_enc: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        timestamps: Optional[torch.Tensor] = None,
        return_intermediates: bool = False,
        return_auxiliary: bool = False,
        explanation_ids: Optional[torch.Tensor] = None,
        uid_idx: Optional[torch.Tensor] = None,
    ):

        if mask is None:
            mask = torch.ones_like(x_enc)
        batch_size = x_enc.shape[0]
        if self.use_dual_dynamics:
            x_encoded, observation_info = self.observation_encoder(
                x_enc, mask, timestamps, return_separate_streams=True
            )

        else:
            x_encoded, observation_info = self.observation_encoder(
                x_enc, mask, timestamps, return_separate_streams=False
            )

        if self.use_dual_dynamics:
            cde_features = self.feature_extractor(
                x_encoded, mask, timestamps, observation_info, return_sequence=True
            )
        else:
            cde_features = self.feature_extractor(
                x_encoded, timestamps, observation_info, return_sequence=True
            )

        # cde_features: [Batch, Seq_Len, d_model]
        llm_embeddings = self.mapping_layer(cde_features)
        mask_token_text = self._mask_to_tokens(mask)
        if self.use_dynamic_prompt:
            feature_cols = self.feature_cols if self.feature_cols is not None else []
            base_prompts = generate_clinical_prompt_batch(
                x_batch=x_enc,
                mask_batch=mask,
                feature_cols=feature_cols,
                task=self.prompt_task,
            )
        else:

            base_prompts = [
                "Analyze sensor data patterns and infer mental health."
            ] * batch_size

        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        # Tokenize Prompts
        prompt_inputs = self.tokenizer(
            text_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(x_enc.device)
        self.tokenizer.padding_side = original_padding_side
        prompt_embeddings = self.llm_model.get_input_embeddings()(
            prompt_inputs.input_ids
        )
        max_positions = getattr(self.llm_model.config, "max_position_embeddings", None)
        ts_len = int(llm_embeddings.shape[1])
        if max_positions is not None and prompt_embeddings.shape[1] + ts_len > max_positions:
            available_prompt = max(1, int(max_positions) - ts_len)
            prompt_embeddings = prompt_embeddings[:, -available_prompt:, :]
            prompt_mask = prompt_mask[:, -available_prompt:]
        ts_mask = torch.ones(batch_size, llm_embeddings.shape[1], dtype=torch.long).to(
            x_enc.device
        )
        full_attention_mask = torch.cat(
            [prompt_mask, ts_mask], dim=1
        )  
        combined_embeddings = torch.cat([prompt_embeddings, llm_embeddings], dim=1)
        llm_outputs = self.llm_model(
            inputs_embeds=combined_embeddings,
            attention_mask=full_attention_mask,  
            output_attentions=True,  
        )

        hidden_states = llm_outputs.last_hidden_state
        attentions = llm_outputs.attentions  


        prompt_len = prompt_embeddings.shape[1]
        ts_hidden = hidden_states[:, prompt_len:, :]  # [B, Seq_Len, llm_dim]
        last_hidden = hidden_states[:, -1, :]  # [Batch, llm_dim]

        missing_logits = self.missing_head(ts_hidden)  # [B, Seq_Len, enc_in]
        mask_ratio_seq = 1.0 - mask.float().mean(dim=2, keepdim=True)
        mask_embedding = self.mask_token_proj(mask_ratio_seq)
        mask_embedding = mask_embedding.requires_grad_(True)
        mask_context = mask_embedding.mean(dim=1)

        mechanism_input = last_hidden + mask_context
        psych_logits = self.mechanism_head(mechanism_input)  # [B, 3]
        psych_vector = torch.sigmoid(psych_logits) * 2.0

        sparse_loss = torch.mean(torch.abs(psych_vector))

        if torch.is_grad_enabled() and psych_vector.requires_grad and mask_embedding.requires_grad:
            mask_grad = torch.autograd.grad(
                outputs=psych_vector.sum(),
                inputs=mask_embedding,
                retain_graph=True,
                create_graph=self.training,
                allow_unused=True,
            )[0]
            if mask_grad is not None:
                mask_saliency = mask_grad.abs().mean()
            else:
                mask_saliency = torch.zeros(1, device=x_enc.device, dtype=psych_vector.dtype).squeeze(0)
        else:
            mask_saliency = torch.zeros(1, device=x_enc.device, dtype=psych_vector.dtype).squeeze(0)

        if self.task_name == "classification":
            logits = self.classifier(last_hidden)  # [Batch, num_classes]
            output = logits

        elif self.task_name == "regression":
            global_out = self.mech_to_score(psych_vector).squeeze(-1)  # [Batch]
            if getattr(self, "use_user_embedding", False) and hasattr(self, "user_embedding"):
                if uid_idx is None:
                    uid_idx = torch.zeros(batch_size, device=x_enc.device, dtype=torch.long)
                uid_idx = uid_idx.view(-1).long()
                uid_idx = torch.clamp(uid_idx, min=0, max=self.user_embedding.num_embeddings - 1)
                uemb = self.user_embedding(uid_idx)
                personal_in = torch.cat([last_hidden, uemb], dim=-1)
                personal_delta = self.user_mlp(personal_in).squeeze(-1)
                output = global_out + personal_delta
            else:
                output = global_out
        else:
            output = self.output_projection(ts_hidden)  # [Batch, Seq_Len, c_out]

        explanation_logits = None
        if self.use_explanation_generation and explanation_ids is not None:
            memory = hidden_states  # [B, total_len, llm_dim]
            # tgt: teacher forcing，shift right
            tgt = explanation_ids[:, :-1]  # [B, T-1]
            tgt_embed = self.explanation_embed(tgt)  # [B, T-1, D]

            # causal mask
            T = tgt.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                T, device=x_enc.device
            )
            dec_out = self.explanation_decoder(
                tgt_embed, memory, tgt_mask=tgt_mask
            )  # [B, T-1, D]
            explanation_logits = self.explanation_head(dec_out)  # [B, T-1, vocab_size]

        if return_intermediates:
            attention_stats = self.analyze_mask_attention(
                attentions=attentions,
                prompt_len=prompt_embeddings.shape[1],
                seq_len=mask.shape[1],
            )
            intermediates = {
                "mask": mask,
                "mask_token_text": mask_token_text,
                "text_prompts": text_prompts,
                "prompt_tokens": prompt_inputs.input_ids,
                "llm_embeddings": llm_embeddings,
                "prompt_embeddings": prompt_embeddings,
                "combined_embeddings": combined_embeddings,
                "attentions": attentions,
                "hidden_states": hidden_states,
                "prompt_len": prompt_embeddings.shape[1],
                "ts_hidden": ts_hidden,
                "missing_logits": missing_logits,
                "psych_vector": psych_vector,
                "psych_mechanism_names": self.psych_mechanism_names,
                "attention_stats": attention_stats,
                "mask_saliency": mask_saliency,
                "sparse_loss": sparse_loss,
            }

            if explanation_logits is not None:
                return output, explanation_logits, intermediates
            return output, intermediates

        if return_auxiliary:
            aux = {
                "missing_logits": missing_logits,
                "psych_vector": psych_vector,
                "mask_token_text": mask_token_text,
                "mask_saliency": mask_saliency,
                "sparse_loss": sparse_loss,
            }
            if explanation_logits is not None:
                return output, explanation_logits, aux
            return output, aux
        
        if explanation_logits is not None:
            return output, explanation_logits
        return output