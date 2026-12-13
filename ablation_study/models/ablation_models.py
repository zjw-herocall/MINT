"""
Ablation Model Module
"""

import torch
import torch.nn as nn
from typing import Optional, List

import os

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))  
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_MODULE_DIR))  
BERT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, 'BERT_config')

class A1_NoMissingnessStream(nn.Module):
    """
    A1: Remove Missingness Stream
    """
    
    def __init__(self, configs):
        super().__init__()
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.enc_in = configs.enc_in
        self.llm_dim = configs.llm_dim
        self.dropout = configs.dropout
        
        self.value_dim = configs.d_model  
        
        # LLM backbone
        self._init_llm(configs)
        
        self.value_encoder = ValueEncoder(configs.enc_in, self.value_dim)
        self.ctpe = ContinuousTimePositionalEncoding(
            d_model=self.value_dim, n_freq=32, learnable=True
        )
        
        self.feature_extractor = NeuralCDEEncoder(
            d_model=self.value_dim,
            use_time_channel=True,
            use_mask_ratio=True,
            vf_hidden=getattr(configs, 'vf_hidden', 128),
            dropout=configs.dropout,
        ) 
     
        self.mapping_layer = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, self.llm_dim),
        )
         
        self._init_task_heads(configs)
        
        self.use_dynamic_prompt = getattr(configs, 'use_dynamic_prompt', True)
        self.feature_cols = getattr(configs, 'feature_cols', [])
    
    def _init_llm(self, configs):
        from transformers import BertConfig, BertModel, BertTokenizer
        
        llm_model = getattr(configs, 'llm_model', 'BERT')
        if llm_model == 'BERT':
            bert_config = BertConfig.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
            bert_config.num_hidden_layers = configs.llm_layers
            bert_config.output_attentions = True
            bert_config.output_hidden_states = True
            self.llm_model = BertModel.from_pretrained(
                BERT_CONFIG_PATH, config=bert_config, local_files_only=True
            )
            self.tokenizer = BertTokenizer.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
    
    def _init_task_heads(self, configs):
        self.mechanism_head = nn.Linear(self.llm_dim, 3)
        self.mech_to_score = nn.Linear(3, 1, bias=False)
        self.use_user_embedding = bool(getattr(configs, 'use_user_embedding', True))
        self.user_emb_dim = int(getattr(configs, 'user_emb_dim', 32))
        self.num_users = int(getattr(configs, 'num_users', 1))
        if self.use_user_embedding:
            self.user_embedding = nn.Embedding(max(1, self.num_users), self.user_emb_dim)
            self.user_mlp = nn.Sequential(
                nn.Linear(self.llm_dim + self.user_emb_dim, configs.d_ff),
                nn.ReLU(),
                nn.Dropout(configs.dropout),
                nn.Linear(configs.d_ff, 1),
            )
        
        self.missing_head = nn.Linear(self.llm_dim, self.enc_in)
        self.mask_token_proj = nn.Linear(1, self.llm_dim)
    
    def _mask_to_tokens(self, mask: torch.Tensor) -> List[str]:
        miss_ratio = 1.0 - mask.float().mean(dim=2)
        token_texts = []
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
    
    
class A3_NoContinuousTimeDynamics(nn.Module):
    """
    A3: Remove Continuou-Time Dynamics
    """
    
    def __init__(self, configs):
        super().__init__()
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.enc_in = configs.enc_in
        self.llm_dim = configs.llm_dim
        self.dropout = configs.dropout
        
        # LLM backbone
        self._init_llm(configs)
        
        self.observation_encoder = TwoStreamObservationEncoder(
            d_inp=configs.enc_in,
            d_model=configs.d_model,
            use_dual_dynamics=True
        )
    
        self.gru_encoder = DiscreteEncoderGRU(
            d_model=configs.d_model,
            dropout=configs.dropout
        )
        
        self.mapping_layer = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, self.llm_dim),
        )
        
        self._init_task_heads(configs)
        
        self.use_dynamic_prompt = getattr(configs, 'use_dynamic_prompt', True)
        self.feature_cols = getattr(configs, 'feature_cols', [])
    
    def _init_llm(self, configs):
        from transformers import BertConfig, BertModel, BertTokenizer
        
        llm_model = getattr(configs, 'llm_model', 'BERT')
        if llm_model == 'BERT':
            bert_config = BertConfig.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
            bert_config.num_hidden_layers = configs.llm_layers
            bert_config.output_attentions = True
            bert_config.output_hidden_states = True
            self.llm_model = BertModel.from_pretrained(
                BERT_CONFIG_PATH, config=bert_config, local_files_only=True
            )
            self.tokenizer = BertTokenizer.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
    
    def _init_task_heads(self, configs):
        self.mechanism_head = nn.Linear(self.llm_dim, 3)
        self.mech_to_score = nn.Linear(3, 1, bias=False)
        
        self.use_user_embedding = bool(getattr(configs, 'use_user_embedding', True))
        self.user_emb_dim = int(getattr(configs, 'user_emb_dim', 32))
        self.num_users = int(getattr(configs, 'num_users', 1))
        
        if self.use_user_embedding:
            self.user_embedding = nn.Embedding(max(1, self.num_users), self.user_emb_dim)
            self.user_mlp = nn.Sequential(
                nn.Linear(self.llm_dim + self.user_emb_dim, configs.d_ff),
                nn.ReLU(),
                nn.Dropout(configs.dropout),
                nn.Linear(configs.d_ff, 1),
            )
        
        self.missing_head = nn.Linear(self.llm_dim, self.enc_in)
        self.mask_token_proj = nn.Linear(1, self.llm_dim)
    
    def _mask_to_tokens(self, mask: torch.Tensor) -> List[str]:
        miss_ratio = 1.0 - mask.float().mean(dim=2)
        token_texts = []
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
    
    def forward(
        self,
        x_enc: torch.Tensor,
        mask: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        uid_idx: Optional[torch.Tensor] = None,
        return_auxiliary: bool = False,
    ):
        batch_size = x_enc.shape[0]
    
        z_val, observation_info = self.observation_encoder(
            x_enc, mask, timestamps, return_separate_streams=True
        )
        
       
        z_miss = observation_info['z_miss']
        z_concat = torch.cat([z_val, z_miss], dim=-1)  # [B, T, d_model]
        
        if z_concat.shape[-1] != self.d_model:
            if not hasattr(self, 'concat_proj'):
                self.concat_proj = nn.Linear(z_concat.shape[-1], self.d_model).to(x_enc.device)
            z_concat = self.concat_proj(z_concat)
    
        encoded_features = self.gru_encoder(z_concat)
       
        llm_embeddings = self.mapping_layer(encoded_features)
        
        mask_token_text = self._mask_to_tokens(mask)
        if self.use_dynamic_prompt:
            base_prompts = generate_clinical_prompt_batch(
                x_batch=x_enc,
                mask_batch=mask,
                feature_cols=self.feature_cols,
                task='phq4',
            )
        else:
            base_prompts = ["Analyze sensor data patterns and infer mental health."] * batch_size
        
        text_prompts = [
            f"Missingness pattern: {mask_token_text[i]}\n{base_prompts[i]}"
            for i in range(batch_size)
        ]
    
        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        prompt_inputs = self.tokenizer(
            text_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(x_enc.device)
        self.tokenizer.padding_side = original_padding_side
        
        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt_inputs.input_ids)
        
        prompt_mask = prompt_inputs.attention_mask
        ts_mask = torch.ones(batch_size, llm_embeddings.shape[1], dtype=torch.long).to(x_enc.device)
        full_attention_mask = torch.cat([prompt_mask, ts_mask], dim=1)
        
        combined_embeddings = torch.cat([prompt_embeddings, llm_embeddings], dim=1)
        
        llm_outputs = self.llm_model(
            inputs_embeds=combined_embeddings,
            attention_mask=full_attention_mask,
            output_attentions=True,
        )
        
        hidden_states = llm_outputs.last_hidden_state
        last_hidden = hidden_states[:, -1, :]
        
        # Mechanism bottleneck
        mask_ratio_seq = 1.0 - mask.float().mean(dim=2, keepdim=True)
        mask_embedding = self.mask_token_proj(mask_ratio_seq)
        mask_context = mask_embedding.mean(dim=1)
        
        mechanism_input = last_hidden + mask_context
        psych_logits = self.mechanism_head(mechanism_input)
        psych_vector = torch.sigmoid(psych_logits) * 2.0
        
        global_out = self.mech_to_score(psych_vector).squeeze(-1)
        
        # Personalized residual
        if self.use_user_embedding and hasattr(self, 'user_embedding'):
            if uid_idx is None:
                uid_idx = torch.zeros(batch_size, device=x_enc.device, dtype=torch.long)
            uid_idx = uid_idx.view(-1).long()
            uid_idx = torch.clamp(uid_idx, min=0, max=self.user_embedding.num_embeddings - 1)
            uemb = self.user_embedding(uid_idx)
            personal_in = torch.cat([last_hidden, uemb], dim=-1)
            personal_delta = self.user_mlp(personal_in).squeeze(-1)
            pred_score = global_out + personal_delta
        else:
            pred_score = global_out
        
        pred_delta = torch.zeros_like(pred_score)
        
        if return_auxiliary:
            aux = {
                'psych_vector': psych_vector,
                'mask_token_text': mask_token_text,
            }
            return (pred_score, pred_delta), aux
        
        return (pred_score, pred_delta)


class A4_NoPromptAlignment(nn.Module):
    """
    A4: Remove Prompt Alignment
    """
    
    def __init__(self, configs):
        super().__init__()
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.enc_in = configs.enc_in
        self.llm_dim = configs.llm_dim
        self.dropout = configs.dropout
        
        # LLM backbone
        self._init_llm(configs)
        
        self.observation_encoder = TwoStreamObservationEncoder(
            d_inp=configs.enc_in,
            d_model=configs.d_model,
            use_dual_dynamics=True
        )
        
        # Neural CDE
        self.feature_extractor = NeuralCDEDualDynamics(
            d_model=configs.d_model,
            use_time_channel=True,
            use_mask_ratio=True,
            vf_hidden=getattr(configs, 'vf_hidden', 128),
            dropout=configs.dropout,
        )
        
        self.mapping_layer = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, self.llm_dim),
        )
    
        self._init_task_heads(configs)
        
        self.use_dynamic_prompt = False
        self.feature_cols = getattr(configs, 'feature_cols', [])
    
    def _init_llm(self, configs):
        from transformers import BertConfig, BertModel, BertTokenizer
        llm_model = getattr(configs, 'llm_model', 'BERT')
        if llm_model == 'BERT':
            bert_config = BertConfig.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
            bert_config.num_hidden_layers = configs.llm_layers
            bert_config.output_attentions = True
            bert_config.output_hidden_states = True
            self.llm_model = BertModel.from_pretrained(
                BERT_CONFIG_PATH, config=bert_config, local_files_only=True
            )
            self.tokenizer = BertTokenizer.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
    
    def _init_task_heads(self, configs):
        self.mechanism_head = nn.Linear(self.llm_dim, 3)
        self.mech_to_score = nn.Linear(3, 1, bias=False)
        
        self.use_user_embedding = bool(getattr(configs, 'use_user_embedding', True))
        self.user_emb_dim = int(getattr(configs, 'user_emb_dim', 32))
        self.num_users = int(getattr(configs, 'num_users', 1))
        
        if self.use_user_embedding:
            self.user_embedding = nn.Embedding(max(1, self.num_users), self.user_emb_dim)
            self.user_mlp = nn.Sequential(
                nn.Linear(self.llm_dim + self.user_emb_dim, configs.d_ff),
                nn.ReLU(),
                nn.Dropout(configs.dropout),
                nn.Linear(configs.d_ff, 1),
            )
        
        self.missing_head = nn.Linear(self.llm_dim, self.enc_in)
        self.mask_token_proj = nn.Linear(1, self.llm_dim)
    
    def forward(
        self,
        x_enc: torch.Tensor,
        mask: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        uid_idx: Optional[torch.Tensor] = None,
        return_auxiliary: bool = False,
    ):
        batch_size = x_enc.shape[0]
        
        z_val, observation_info = self.observation_encoder(
            x_enc, mask, timestamps, return_separate_streams=True
        )
    
        cde_features = self.feature_extractor(
            z_val, mask, timestamps, observation_info, return_sequence=True
        )

        llm_embeddings = self.mapping_layer(cde_features)
        
      
        #  Full 1 attention mask
        full_attention_mask = torch.ones(
            batch_size, llm_embeddings.shape[1], dtype=torch.long
        ).to(x_enc.device)

        llm_outputs = self.llm_model(
            inputs_embeds=llm_embeddings,
            attention_mask=full_attention_mask,
            output_attentions=True,
        )
        
        hidden_states = llm_outputs.last_hidden_state
            
        last_hidden = hidden_states[:, -1, :]
        
        # Mechanism bottleneck
        mask_ratio_seq = 1.0 - mask.float().mean(dim=2, keepdim=True)
        mask_embedding = self.mask_token_proj(mask_ratio_seq)
        mask_context = mask_embedding.mean(dim=1)
        
        mechanism_input = last_hidden + mask_context
        psych_logits = self.mechanism_head(mechanism_input)
        psych_vector = torch.sigmoid(psych_logits) * 2.0
        
        global_out = self.mech_to_score(psych_vector).squeeze(-1)
        
        # Personalized residual
        if self.use_user_embedding and hasattr(self, 'user_embedding'):
            if uid_idx is None:
                uid_idx = torch.zeros(batch_size, device=x_enc.device, dtype=torch.long)
            uid_idx = uid_idx.view(-1).long()
            uid_idx = torch.clamp(uid_idx, min=0, max=self.user_embedding.num_embeddings - 1)
            uemb = self.user_embedding(uid_idx)
            personal_in = torch.cat([last_hidden, uemb], dim=-1)
            personal_delta = self.user_mlp(personal_in).squeeze(-1)
            pred_score = global_out + personal_delta
        else:
            pred_score = global_out
        
        pred_delta = torch.zeros_like(pred_score)
        
        if return_auxiliary:
            aux = {
                'psych_vector': psych_vector,
            }
            return (pred_score, pred_delta), aux
        
        return (pred_score, pred_delta)


class A5_NoMechanismBottleneck(nn.Module):
    """
    A5: Remove Mechanism Bottleneck
    """
    
    def __init__(self, configs):
        super().__init__()
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.enc_in = configs.enc_in
        self.llm_dim = configs.llm_dim
        self.dropout = configs.dropout
        
        # LLM backbone
        self._init_llm(configs)

        self.observation_encoder = TwoStreamObservationEncoder(
            d_inp=configs.enc_in,
            d_model=configs.d_model,
            use_dual_dynamics=True
        )
        
        # Neural CDE
        self.feature_extractor = NeuralCDEDualDynamics(
            d_model=configs.d_model,
            use_time_channel=True,
            use_mask_ratio=True,
            vf_hidden=getattr(configs, 'vf_hidden', 128),
            dropout=configs.dropout,
        )

        self.mapping_layer = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, self.llm_dim),
        )
        
        self.simple_regressor = nn.Sequential(
            nn.Linear(self.llm_dim, configs.d_ff),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, 1),
        )
 
        self.use_user_embedding = bool(getattr(configs, 'use_user_embedding', True))
        self.user_emb_dim = int(getattr(configs, 'user_emb_dim', 32))
        self.num_users = int(getattr(configs, 'num_users', 1))
        
        if self.use_user_embedding:
            self.user_embedding = nn.Embedding(max(1, self.num_users), self.user_emb_dim)
            self.user_mlp = nn.Sequential(
                nn.Linear(self.llm_dim + self.user_emb_dim, configs.d_ff),
                nn.ReLU(),
                nn.Dropout(configs.dropout),
                nn.Linear(configs.d_ff, 1),
            )
        
        self.missing_head = nn.Linear(self.llm_dim, self.enc_in)
        self.mask_token_proj = nn.Linear(1, self.llm_dim)
 
        self.use_dynamic_prompt = getattr(configs, 'use_dynamic_prompt', True)
        self.feature_cols = getattr(configs, 'feature_cols', [])
    
    def _init_llm(self, configs):
        from transformers import BertConfig, BertModel, BertTokenizer
        
        llm_model = getattr(configs, 'llm_model', 'BERT')
        if llm_model == 'BERT':
            bert_config = BertConfig.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
            bert_config.num_hidden_layers = configs.llm_layers
            bert_config.output_attentions = True
            bert_config.output_hidden_states = True
            self.llm_model = BertModel.from_pretrained(
                BERT_CONFIG_PATH, config=bert_config, local_files_only=True
            )
            self.tokenizer = BertTokenizer.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
    
    def _mask_to_tokens(self, mask: torch.Tensor) -> List[str]:
        miss_ratio = 1.0 - mask.float().mean(dim=2)
        token_texts = []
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
    
    def forward(
        self,
        x_enc: torch.Tensor,
        mask: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        uid_idx: Optional[torch.Tensor] = None,
        return_auxiliary: bool = False,
    ):
        batch_size = x_enc.shape[0]

        z_val, observation_info = self.observation_encoder(
            x_enc, mask, timestamps, return_separate_streams=True
        )
        
        cde_features = self.feature_extractor(
            z_val, mask, timestamps, observation_info, return_sequence=True
        )

        llm_embeddings = self.mapping_layer(cde_features)

        mask_token_text = self._mask_to_tokens(mask)
        if self.use_dynamic_prompt:
            base_prompts = generate_clinical_prompt_batch(
                x_batch=x_enc,
                mask_batch=mask,
                feature_cols=self.feature_cols,
                task='phq4',
            )
        else:
            base_prompts = ["Analyze sensor data patterns and infer mental health."] * batch_size
        
        text_prompts = [
            f"Missingness pattern: {mask_token_text[i]}\n{base_prompts[i]}"
            for i in range(batch_size)
        ]
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        prompt_inputs = self.tokenizer(
            text_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(x_enc.device)
        self.tokenizer.padding_side = original_padding_side
        
        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt_inputs.input_ids)
        
        prompt_mask = prompt_inputs.attention_mask
        ts_mask = torch.ones(batch_size, llm_embeddings.shape[1], dtype=torch.long).to(x_enc.device)
        full_attention_mask = torch.cat([prompt_mask, ts_mask], dim=1)
        
        combined_embeddings = torch.cat([prompt_embeddings, llm_embeddings], dim=1)
        
        llm_outputs = self.llm_model(
            inputs_embeds=combined_embeddings,
            attention_mask=full_attention_mask,
            output_attentions=True,
        )
        
        hidden_states = llm_outputs.last_hidden_state
        last_hidden = hidden_states[:, -1, :]

        pred_score = self.simple_regressor(last_hidden).squeeze(-1)

        if self.use_user_embedding and hasattr(self, 'user_embedding'):
            if uid_idx is None:
                uid_idx = torch.zeros(batch_size, device=x_enc.device, dtype=torch.long)
            uid_idx = uid_idx.view(-1).long()
            uid_idx = torch.clamp(uid_idx, min=0, max=self.user_embedding.num_embeddings - 1)
            uemb = self.user_embedding(uid_idx)
            personal_in = torch.cat([last_hidden, uemb], dim=-1)
            personal_delta = self.user_mlp(personal_in).squeeze(-1)
            pred_score = pred_score + personal_delta
        
        pred_delta = torch.zeros_like(pred_score)
        
        if return_auxiliary:
            aux = {
                'mask_token_text': mask_token_text,
            }
            return (pred_score, pred_delta), aux
        
        return (pred_score, pred_delta)


class A2_NoDualStreamDecoupling(nn.Module):
    """
    A2: Remove Dual-Stream Decoupling (Single-Stream Early Fusion)
    """
    
    def __init__(self, configs):
        super().__init__()
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.enc_in = configs.enc_in
        self.llm_dim = configs.llm_dim
        self.dropout = configs.dropout
        
        # LLM backbone
        self._init_llm(configs)
        self.early_fusion_encoder = nn.Sequential(
            nn.Linear(configs.enc_in * 2 + 1, configs.d_model),  # x, mask, mask_ratio
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_model, configs.d_model),
            nn.LayerNorm(configs.d_model)
        )
        self.ctpe = ContinuousTimePositionalEncoding(
            d_model=configs.d_model, n_freq=32, learnable=True
        )

        self.feature_extractor = NeuralCDEEncoder(
            d_model=configs.d_model,
            use_time_channel=True,
            use_mask_ratio=True,
            vf_hidden=getattr(configs, 'vf_hidden', 128),
            dropout=configs.dropout,
        )

        self.mapping_layer = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, self.llm_dim),
        )

        self._init_task_heads(configs)

        self.use_dynamic_prompt = getattr(configs, 'use_dynamic_prompt', True)
        self.feature_cols = getattr(configs, 'feature_cols', [])
    
    def _init_llm(self, configs):
        from transformers import BertConfig, BertModel, BertTokenizer
        llm_model = getattr(configs, 'llm_model', 'BERT')
        if llm_model == 'BERT':
            bert_config = BertConfig.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
            bert_config.num_hidden_layers = configs.llm_layers
            bert_config.output_attentions = True
            bert_config.output_hidden_states = True
            self.llm_model = BertModel.from_pretrained(
                BERT_CONFIG_PATH, config=bert_config, local_files_only=True
            )
            self.tokenizer = BertTokenizer.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
    
    def _init_task_heads(self, configs):
        self.mechanism_head = nn.Linear(self.llm_dim, 3)
        self.mech_to_score = nn.Linear(3, 1, bias=False)
        
        self.use_user_embedding = bool(getattr(configs, 'use_user_embedding', True))
        self.user_emb_dim = int(getattr(configs, 'user_emb_dim', 32))
        self.num_users = int(getattr(configs, 'num_users', 1))
        
        if self.use_user_embedding:
            self.user_embedding = nn.Embedding(max(1, self.num_users), self.user_emb_dim)
            self.user_mlp = nn.Sequential(
                nn.Linear(self.llm_dim + self.user_emb_dim, configs.d_ff),
                nn.ReLU(),
                nn.Dropout(configs.dropout),
                nn.Linear(configs.d_ff, 1),
            )
        
        self.missing_head = nn.Linear(self.llm_dim, self.enc_in)
        self.mask_token_proj = nn.Linear(1, self.llm_dim)
    
    def _mask_to_tokens(self, mask: torch.Tensor) -> List[str]:
        miss_ratio = 1.0 - mask.float().mean(dim=2)
        token_texts = []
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
    
    def forward(
        self,
        x_enc: torch.Tensor,
        mask: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        uid_idx: Optional[torch.Tensor] = None,
        return_auxiliary: bool = False,
    ):
        batch_size, seq_len, n_features = x_enc.shape

        masked_x = x_enc * mask
        mask_float = mask.float()
        mask_ratio = mask_float.mean(dim=-1, keepdim=True)  # [B, T, 1]

        fused_input = torch.cat([masked_x, mask_float, mask_ratio], dim=-1)
        
        fused_embed = self.early_fusion_encoder(fused_input)  # [B, T, d_model]

        if timestamps is not None:
            time_embed = self.ctpe(timestamps)
            fused_embed = fused_embed + time_embed

        observation_info = {'mask_ratio': mask_ratio.squeeze(-1)}
        cde_features = self.feature_extractor(
            fused_embed, timestamps, observation_info, return_sequence=True
        )

        llm_embeddings = self.mapping_layer(cde_features)
        
        mask_token_text = self._mask_to_tokens(mask)
        if self.use_dynamic_prompt:
            base_prompts = generate_clinical_prompt_batch(
                x_batch=x_enc,
                mask_batch=mask,
                feature_cols=self.feature_cols,
                task='phq4',
            )
        else:
            base_prompts = ["Analyze sensor data patterns and infer mental health."] * batch_size
        
        text_prompts = [
            f"Missingness pattern: {mask_token_text[i]}\n{base_prompts[i]}"
            for i in range(batch_size)
        ]
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        prompt_inputs = self.tokenizer(
            text_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(x_enc.device)
        self.tokenizer.padding_side = original_padding_side
        
        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt_inputs.input_ids)
        
        prompt_mask = prompt_inputs.attention_mask
        ts_mask = torch.ones(batch_size, llm_embeddings.shape[1], dtype=torch.long).to(x_enc.device)
        full_attention_mask = torch.cat([prompt_mask, ts_mask], dim=1)
        
        combined_embeddings = torch.cat([prompt_embeddings, llm_embeddings], dim=1)
        
        llm_outputs = self.llm_model(
            inputs_embeds=combined_embeddings,
            attention_mask=full_attention_mask,
            output_attentions=True,
        )
        
        hidden_states = llm_outputs.last_hidden_state
        last_hidden = hidden_states[:, -1, :]
        
        # Mechanism bottleneck
        mask_ratio_seq = 1.0 - mask.float().mean(dim=2, keepdim=True)
        mask_embedding = self.mask_token_proj(mask_ratio_seq)
        mask_context = mask_embedding.mean(dim=1)
        
        mechanism_input = last_hidden + mask_context
        psych_logits = self.mechanism_head(mechanism_input)
        psych_vector = torch.sigmoid(psych_logits) * 2.0
        
        global_out = self.mech_to_score(psych_vector).squeeze(-1)
        
        # Personalized residual
        if self.use_user_embedding and hasattr(self, 'user_embedding'):
            if uid_idx is None:
                uid_idx = torch.zeros(batch_size, device=x_enc.device, dtype=torch.long)
            uid_idx = uid_idx.view(-1).long()
            uid_idx = torch.clamp(uid_idx, min=0, max=self.user_embedding.num_embeddings - 1)
            uemb = self.user_embedding(uid_idx)
            personal_in = torch.cat([last_hidden, uemb], dim=-1)
            personal_delta = self.user_mlp(personal_in).squeeze(-1)
            pred_score = global_out + personal_delta
        else:
            pred_score = global_out
        
        pred_delta = torch.zeros_like(pred_score)
        
        if return_auxiliary:
            aux = {
                'psych_vector': psych_vector,
                'mask_token_text': mask_token_text,
            }
            return (pred_score, pred_delta), aux
        
        return (pred_score, pred_delta)

class A7_NoDeltaLoss(nn.Module):
    """
    A7: MINT w/o $\mathcal{L}_{\Delta}$
    """
    
    def __init__(self, configs):
        super().__init__()
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
        self.enc_in = configs.enc_in
        self.llm_dim = configs.llm_dim
        self.dropout = configs.dropout
        
        # LLM backbone
        self._init_llm(configs)
        
        self.observation_encoder = TwoStreamObservationEncoder(
            d_inp=configs.enc_in,
            d_model=configs.d_model,
            use_dual_dynamics=True
        )

        self.feature_extractor = NeuralCDEDualDynamics(
            d_model=configs.d_model,
            use_time_channel=True,
            use_mask_ratio=True,
            vf_hidden=getattr(configs, 'vf_hidden', 128),
            dropout=configs.dropout,
        )

        self.mapping_layer = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, self.llm_dim),
        )

        self._init_task_heads(configs)

        self.use_dynamic_prompt = getattr(configs, 'use_dynamic_prompt', True)
        self.feature_cols = getattr(configs, 'feature_cols', [])
    
    def _init_llm(self, configs):

        from transformers import BertConfig, BertModel, BertTokenizer
        
        llm_model = getattr(configs, 'llm_model', 'BERT')
        
        if llm_model == 'BERT':
            bert_config = BertConfig.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
            bert_config.num_hidden_layers = configs.llm_layers
            bert_config.output_attentions = True
            bert_config.output_hidden_states = True
            self.llm_model = BertModel.from_pretrained(
                BERT_CONFIG_PATH, config=bert_config, local_files_only=True
            )
            self.tokenizer = BertTokenizer.from_pretrained(BERT_CONFIG_PATH, local_files_only=True)
        else:
            raise ValueError(f"Unsupported LLM: {llm_model}")
    
    def _init_task_heads(self, configs):

        # 3D Mechanism Bottleneck
        self.mechanism_head = nn.Linear(self.llm_dim, 3)
        self.mech_to_score = nn.Linear(3, 1, bias=False)
        
        # Personalized Residual
        self.use_user_embedding = bool(getattr(configs, 'use_user_embedding', True))
        self.user_emb_dim = int(getattr(configs, 'user_emb_dim', 32))
        self.num_users = int(getattr(configs, 'num_users', 1))
        
        if self.use_user_embedding:
            self.user_embedding = nn.Embedding(max(1, self.num_users), self.user_emb_dim)
            self.user_mlp = nn.Sequential(
                nn.Linear(self.llm_dim + self.user_emb_dim, configs.d_ff),
                nn.ReLU(),
                nn.Dropout(configs.dropout),
                nn.Linear(configs.d_ff, 1),
            )
        
        # Missingness reconstruction
        self.missing_head = nn.Linear(self.llm_dim, self.enc_in)
        self.mask_token_proj = nn.Linear(1, self.llm_dim)
        
        self.psych_mechanism_names = [
            "withdrawal_index",
            "engagement_decay", 
            "rhythm_fragmentation",
        ]
    
    def _mask_to_tokens(self, mask: torch.Tensor) -> List[str]:
        miss_ratio = 1.0 - mask.float().mean(dim=2)
        token_texts = []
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
    
    def forward(
        self,
        x_enc: torch.Tensor,
        mask: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
        uid_idx: Optional[torch.Tensor] = None,
        return_auxiliary: bool = False,
    ):
      
        batch_size = x_enc.shape[0]
        
        z_val, observation_info = self.observation_encoder(
            x_enc, mask, timestamps, return_separate_streams=True
        )

        cde_features = self.feature_extractor(
            z_val, mask, timestamps, observation_info, return_sequence=True
        )
        

        llm_embeddings = self.mapping_layer(cde_features)

        mask_token_text = self._mask_to_tokens(mask)
        if self.use_dynamic_prompt:
            base_prompts = generate_clinical_prompt_batch(
                x_batch=x_enc,
                mask_batch=mask,
                feature_cols=self.feature_cols,
                task='phq4',
            )
        else:
            base_prompts = ["Analyze sensor data patterns and infer mental health."] * batch_size
        
        text_prompts = [
            f"Missingness pattern: {mask_token_text[i]}\n{base_prompts[i]}"
            for i in range(batch_size)
        ]
        
        # Tokenize prompts
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        prompt_inputs = self.tokenizer(
            text_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(x_enc.device)
        self.tokenizer.padding_side = original_padding_side
        
        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt_inputs.input_ids)
        
        # Attention mask
        prompt_mask = prompt_inputs.attention_mask
        ts_mask = torch.ones(batch_size, llm_embeddings.shape[1], dtype=torch.long).to(x_enc.device)
        full_attention_mask = torch.cat([prompt_mask, ts_mask], dim=1)

        combined_embeddings = torch.cat([prompt_embeddings, llm_embeddings], dim=1)

        llm_outputs = self.llm_model(
            inputs_embeds=combined_embeddings,
            attention_mask=full_attention_mask,
            output_attentions=True,
        )
        
        hidden_states = llm_outputs.last_hidden_state
        prompt_len = prompt_embeddings.shape[1]
        ts_hidden = hidden_states[:, prompt_len:, :]
        last_hidden = hidden_states[:, -1, :]
        
        # Missingness reconstruction
        missing_logits = self.missing_head(ts_hidden)
        
        # Mask embedding
        mask_ratio_seq = 1.0 - mask.float().mean(dim=2, keepdim=True)
        mask_embedding = self.mask_token_proj(mask_ratio_seq)
        mask_context = mask_embedding.mean(dim=1)
        
        # 3D Mechanism Bottleneck
        mechanism_input = last_hidden + mask_context
        psych_logits = self.mechanism_head(mechanism_input)
        psych_vector = torch.sigmoid(psych_logits) * 2.0
        
        # Sparse constraint
        sparse_loss = torch.mean(torch.abs(psych_vector))
        
        # Global prediction via mechanism decomposition
        global_out = self.mech_to_score(psych_vector).squeeze(-1)
        
        # Personalized residual
        if self.use_user_embedding and hasattr(self, 'user_embedding'):
            if uid_idx is None:
                uid_idx = torch.zeros(batch_size, device=x_enc.device, dtype=torch.long)
            uid_idx = uid_idx.view(-1).long()
            uid_idx = torch.clamp(uid_idx, min=0, max=self.user_embedding.num_embeddings - 1)
            uemb = self.user_embedding(uid_idx)
            personal_in = torch.cat([last_hidden, uemb], dim=-1)
            personal_delta = self.user_mlp(personal_in).squeeze(-1)
            pred_score = global_out + personal_delta
        else:
            pred_score = global_out
        
        pred_delta = torch.zeros_like(pred_score)
        
        if return_auxiliary:
            aux = {
                'missing_logits': missing_logits,
                'psych_vector': psych_vector,
                'sparse_loss': sparse_loss,
                'mask_token_text': mask_token_text,
            }
            return (pred_score, pred_delta), aux
        
        return (pred_score, pred_delta)


ABLATION_VARIANTS = {
    'A1_no_missingness_stream': A1_NoMissingnessStream,
    'A2_no_dual_stream_decoupling': A2_NoDualStreamDecoupling,
    'A3_no_continuous_time_dynamics': A3_NoContinuousTimeDynamics,
    'A4_no_prompt_alignment': A4_NoPromptAlignment,
    'A5_no_mechanism_bottleneck': A5_NoMechanismBottleneck,
    'A7_no_delta_loss': A7_NoDeltaLoss,
}

