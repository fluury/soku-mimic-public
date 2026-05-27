"""
Main Model definition file.
Defines the model architecture and returns it for use.
"""


import torch
import torch.nn as nn
from pathlib import Path
from SokuMimic.config_manager import MODELDATA_DIR, get_config, load_config, DEVICE
from SokuMimic.data_processing.Tags import EXPERT_TAGS_LIST, DEFAULT_EXPERT
from SokuMimic.logger import get_logger


def save_model(model, scaler_dict, save_path):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "scaler_state_dict": scaler_dict
    }
    torch.save(obj=checkpoint, f=save_path)


def get_model(device, use_existing=False, remember_last_shared_out=False, model_folder_name=None,
              model_name="model.pth", config_path="train_config.json", encoder_reuse_hidden=False):
    # ---------------------------
    # |     Hyperparameters     | -------------------------------------------------------------------------------------
    # ---------------------------
    # Get the directory where the script is located
    load_config(Path(config_path))
    config = get_config()

    logger = get_logger()

    # Model Settings
    MODEL_SAVE_LOCATION = MODELDATA_DIR / "models"

    LSTM_INPUT_SIZE = 44 + 10 + 12 + (15 * 2) * 2  # Amount of Input Features
    LSTM_OUTPUT_SIZE = 10  # Amount of Buttons to predict
    LSTM_LAYERS = config["MODEL_SETTINGS"]["LSTM_LAYERS"]
    LSTM_LAYERS_EXPERT = config["MODEL_SETTINGS"]["EXPERT_LSTM_LAYERS"]
    LSTM_HIDDEN_SIZE = config["MODEL_SETTINGS"]["LSTM_HIDDEN_SIZE"]

    LSTM_DROPOUT_RATE = config["MODEL_SETTINGS"]["LSTM_DROPOUT_RATE"]

    ACTION_EMBEDDINGS_NUM = 359
    ACTION_EMBEDDINGS_DIM = 48  # Should be roughly square root of ACTION_EMBEDDINGS_COUNT, usually

    SUBACTION_EMBEDDINGS_NUM = 24  # Pulled this number out of my ass, surely there isn't an action with 24 subactions
    SUBACTION_EMBEDDINGS_DIM = 8

    PROJ_BLOB_AMOUNT = config["OBJECT_SETTINGS"]["BLOB_AMOUNT"]
    PROJ_ACTION_EMBEDDINGS_NUM = 109
    PROJ_ACTION_EMBEDDINGS_DIM = 24

    CARD_EMBEDDINGS_NUM = 57
    CARD_EMBEDDINGS_DIM = 16

    WEATHER_EMBEDDINGS_NUM = 22
    WEATHER_EMBEDDINGS_DIM = 8

    CHARACTER_EMBEDDINGS_NUM = 22
    CHARACTER_EMBEDDINGS_DIM = 8

    USE_MIXED_PRECISION = config["TRAINING_SETTINGS"]["USE_MIXED_PRECISION"]

    # ---------------------------
    # | ActionSubActionEmbedder | -------------------------------------------------------------------------------------
    # ---------------------------
    class ActionSubActionEmbedding(nn.Module):
        """
        Small MLP for Action Embeddings + dealing with BlockID (Subactions to the Actions, basically)
        Also handles proj actions
        """

        def __init__(self):
            super(ActionSubActionEmbedding, self).__init__()
            # Action Embedding Layer
            self.action_embedding = nn.Embedding(num_embeddings=ACTION_EMBEDDINGS_NUM,
                                                 embedding_dim=ACTION_EMBEDDINGS_DIM)

            self.subaction_embedding = nn.Embedding(num_embeddings=SUBACTION_EMBEDDINGS_NUM,
                                                    embedding_dim=SUBACTION_EMBEDDINGS_DIM)

            self.proj_action_embedding = nn.Embedding(num_embeddings=PROJ_ACTION_EMBEDDINGS_NUM,
                                                      embedding_dim=PROJ_ACTION_EMBEDDINGS_DIM)

            # A small MLP to condition subaction embedding on action embedding
            SUBACTION_MLP_DIM = ACTION_EMBEDDINGS_DIM + SUBACTION_EMBEDDINGS_DIM
            self.subaction_mlp = nn.Sequential(
                nn.Linear(SUBACTION_MLP_DIM, SUBACTION_MLP_DIM*2),
                nn.ReLU(),
                nn.Linear(SUBACTION_MLP_DIM*2, SUBACTION_EMBEDDINGS_DIM),
                nn.ReLU()
            )

            # Character condition MLP for action_embed
            CHAR_COND_ACTION_DIM = ACTION_EMBEDDINGS_DIM + CHARACTER_EMBEDDINGS_DIM
            self.char_cond_action_mlp = nn.Sequential(
                nn.Linear(CHAR_COND_ACTION_DIM, CHAR_COND_ACTION_DIM*2),
                nn.ReLU(),
                nn.Linear(CHAR_COND_ACTION_DIM*2, ACTION_EMBEDDINGS_DIM),
                nn.ReLU()
            )

            # Character condition MLP for subaction_embed
            CHAR_COND_SUBACTION_DIM = SUBACTION_EMBEDDINGS_DIM + CHARACTER_EMBEDDINGS_DIM
            self.char_cond_subaction_mlp = nn.Sequential(
                nn.Linear(CHAR_COND_SUBACTION_DIM, CHAR_COND_SUBACTION_DIM*2),
                nn.ReLU(),
                nn.Linear(CHAR_COND_SUBACTION_DIM*2, SUBACTION_EMBEDDINGS_DIM),
                nn.ReLU()
            )

            # Character condition MLP for proj_action_embed
            CHAR_COND_PROJ_ACTION_DIM = PROJ_ACTION_EMBEDDINGS_DIM + CHARACTER_EMBEDDINGS_DIM
            self.char_cond_proj_action_mlp = nn.Sequential(
                nn.Linear(CHAR_COND_PROJ_ACTION_DIM, CHAR_COND_PROJ_ACTION_DIM*2),
                nn.ReLU(),
                nn.Linear(CHAR_COND_PROJ_ACTION_DIM*2, PROJ_ACTION_EMBEDDINGS_DIM),
                nn.ReLU()
            )

        def forward(self, action_id, subaction_id, proj_action_ids, character_embed):
            # --- EMBED ACTIONS ---------------------------------------------------------------------------------------
            action_embedded = self.action_embedding(action_id)  # Shape: [batch_size, seq_len, action_embed_dim]
            subaction_embedded = self.subaction_embedding(subaction_id)  # Shape: [batch_size, seq_len, subaction_embed_dim]
            proj_actions_embedded = self.proj_action_embedding(proj_action_ids)  # Shape: [batch_size, seq_len, BLOB_AMOUNT, embedding_dim]

            # --- CONDITION SUBACTION TO ACTION -----------------------------------------------------------------------
            combined = torch.cat((action_embedded, subaction_embedded), dim=-1)  # Shape: [batch_size, seq_len, action_embed_dim + subaction_embed_dim]
            conditioned_subaction = self.subaction_mlp(combined)  # Shape: [batch_size, seq_len, subaction_embed_dim]

            # --- CONDITION EVERYTHING TO CHARACTER -------------------------------------------------------------------
            # "Normal" Cat tensors
            action_char_combined = torch.cat((action_embedded, character_embed), dim=-1)
            subaction_char_combined = torch.cat((conditioned_subaction, character_embed), dim=-1)

            # Proj Cat tensor
            blob_amount = proj_actions_embedded.size(2)
            character_embed_expanded_proj = character_embed.unsqueeze(2) # [batch, seq_len, 1, embed_dim]
            character_embed_expanded_proj = character_embed_expanded_proj.expand(-1, -1, blob_amount, -1)
            proj_actions_char_combined = torch.cat((proj_actions_embedded, character_embed_expanded_proj), dim=-1)

            # Blast through MLPs
            final_action_embed = self.char_cond_action_mlp(action_char_combined)
            final_subaction_embed = self.char_cond_subaction_mlp(subaction_char_combined)
            final_proj_actions_embedded = self.char_cond_proj_action_mlp(proj_actions_char_combined)

            return final_action_embed, final_subaction_embed, final_proj_actions_embedded

    # ---------------------------
    # |         Encoder         | -------------------------------------------------------------------------------------
    # ---------------------------
    class Encoder(nn.Module):
        """
        Takes past N game frames and summarizes it into a fixed-size hidden state for the Decoder.
        Provides context for the Decoder to generate a new sequence.
        """

        def __init__(self, reuse_hidden=False):
            super(Encoder, self).__init__()
            # Action Embedding
            self.action_embedder = ActionSubActionEmbedding()

            # Card Embedding
            self.card_embedder = nn.Embedding(num_embeddings=CARD_EMBEDDINGS_NUM,
                                                 embedding_dim=CARD_EMBEDDINGS_DIM)
            # Small MLP to condition cards to characters
            CHAR_COND_CARD_MLP_DIM = CARD_EMBEDDINGS_DIM + CHARACTER_EMBEDDINGS_DIM
            self.char_cond_card_mlp = nn.Sequential(
                nn.Linear(CHAR_COND_CARD_MLP_DIM, CHAR_COND_CARD_MLP_DIM*2),
                nn.ReLU(),
                nn.Linear(CHAR_COND_CARD_MLP_DIM*2, CARD_EMBEDDINGS_DIM),
                nn.ReLU()
            )

            # Weather Embedding
            self.weather_embedder = nn.Embedding(num_embeddings=WEATHER_EMBEDDINGS_NUM,
                                                 embedding_dim=WEATHER_EMBEDDINGS_DIM)
            # Character Embedding
            self.character_embedder = nn.Embedding(num_embeddings=CHARACTER_EMBEDDINGS_NUM,
                                                   embedding_dim=CHARACTER_EMBEDDINGS_DIM)

            # LSTM Layer
            # Input Size is:
            # Input size - Embedded_Data_Columns + Embedded_Data_Columns * Respective_embed_dimensions
            # Need to adjust this whenever we mess with that
            # Account for Action Embeddings
            input_size = LSTM_INPUT_SIZE - 2 + 2 * ACTION_EMBEDDINGS_DIM
            input_size = input_size - 2 + 2 * SUBACTION_EMBEDDINGS_DIM
            input_size = input_size + (8 * PROJ_BLOB_AMOUNT) * 2  # Numerical Proj Features
            input_size = input_size + (3 * PROJ_BLOB_AMOUNT) * 2  # Boolean Proj Features
            input_size = input_size + (PROJ_ACTION_EMBEDDINGS_DIM * PROJ_BLOB_AMOUNT) * 2  # Proj Embeddings
            input_size = input_size + (CARD_EMBEDDINGS_DIM * 5) * 2  # Card Embeddings
            input_size = input_size + WEATHER_EMBEDDINGS_DIM * 2  # 2 for displayed and active weather
            input_size = input_size + CHARACTER_EMBEDDINGS_DIM * 2 # Character embeddings
            self.lstm = nn.LSTM(input_size, LSTM_HIDDEN_SIZE, LSTM_LAYERS, batch_first=True, dropout=LSTM_DROPOUT_RATE)

            self.drop = nn.Dropout(LSTM_DROPOUT_RATE)

            # Cache for hidden state during inference
            self.reuse_hidden = reuse_hidden
            self.last_hidden = None
            if reuse_hidden:
                logger.info("!!!! ------- ENCODER WILL REUSE HIDDEN STATE --------- !!!!")
                self.init_hidden()

        def init_hidden(self):
            # Reset the LSTM cache to avoid drift
            # batch_size is 1 since this is only relevant for inference.
            h0 = torch.zeros(LSTM_LAYERS, 1, LSTM_HIDDEN_SIZE, device=DEVICE)
            c0 = torch.zeros(LSTM_LAYERS, 1, LSTM_HIDDEN_SIZE, device=DEVICE)
            self.last_hidden = (h0, c0)

        def forward(self, x):
            # x is a dictionary with 3 tensors with shape [batch_size, seq_len, specific_feature_type_len]
            numerical_data = x["numerical_features"]
            boolean_data = x["boolean_features"]
            action_data = x["action_features"]
            proj_action_data = x["proj_blob_action_features"]  # [batch_size, seq_len, action_ids]
            card_data = x["card_features"]  # 5 Cards for each player, 5 p1, 5 p2
            weather_data = x["weather_features"]
            character_data = x["characters"] # [batch_size, seq_len, 2] (Order: (target_side, opponent))

            # Process character IDs
            p1_char = character_data[:, :, 0]
            p2_char = character_data[:, :, 1]
            p1_char_embed = self.character_embedder(p1_char)
            p2_char_embed = self.character_embedder(p2_char)

            # Process Categorical Action Data using embeddings
            action_seq_p1 = action_data[:, :, 0]
            subaction_seq_p1 = action_data[:, :, 1]
            proj_actions_p1 = proj_action_data[:, :, :PROJ_BLOB_AMOUNT]
            action_seq_p2 = action_data[:, :, 2]
            subaction_seq_p2 = action_data[:, :, 3]
            proj_actions_p2 = proj_action_data[:, :, PROJ_BLOB_AMOUNT:]
            action_embed_p1, cond_subaction_embed_p1, proj_actions_embed_p1 = self.action_embedder(action_seq_p1,subaction_seq_p1,proj_actions_p1, p1_char_embed)
            action_embed_p2, cond_subaction_embed_p2, proj_actions_embed_p2 = self.action_embedder(action_seq_p2,subaction_seq_p2,proj_actions_p2, p2_char_embed)

            # flatten proj_actions_embed for concatenation
            batch_size, seq_len, blob_amount, emb_dim = proj_actions_embed_p1.shape
            proj_actions_embed_p1 = proj_actions_embed_p1.view(batch_size, seq_len, blob_amount * emb_dim)
            proj_actions_embed_p2 = proj_actions_embed_p2.view(batch_size, seq_len, blob_amount * emb_dim)

            # Cards
            card_seq_p1 = card_data[:, :, :5]
            card_seq_p2 = card_data[:, :, 5:]
            card_embed_p1 = self.card_embedder(card_seq_p1)  # Shape: [batch_size, seq_len, 5, embedding_dim]
            card_embed_p2 = self.card_embedder(card_seq_p2)

            deck_size = card_embed_p1.size(2)
            p1_char_embed_card_expand = p1_char_embed.unsqueeze(2)
            p1_char_embed_card_expand = p1_char_embed_card_expand.expand(-1, -1, deck_size, -1)
            p2_char_embed_card_expand = p2_char_embed.unsqueeze(2)
            p2_char_embed_card_expand = p2_char_embed_card_expand.expand(-1, -1, deck_size, -1)
            p1_char_embed_card_combined = torch.cat((card_embed_p1, p1_char_embed_card_expand), dim=-1)
            p2_char_embed_card_combined = torch.cat((card_embed_p2, p2_char_embed_card_expand), dim=-1)

            cond_card_embed_p1 = self.char_cond_card_mlp(p1_char_embed_card_combined)
            cond_card_embed_p2 = self.char_cond_card_mlp(p2_char_embed_card_combined)

            # Flatten
            batch_size, seq_len, card_amount, emb_dim = card_embed_p1.shape
            cond_card_embed_p1 = cond_card_embed_p1.view(batch_size, seq_len, deck_size * emb_dim)
            cond_card_embed_p2 = cond_card_embed_p2.view(batch_size, seq_len, deck_size * emb_dim)

            # Weather
            displayed_weather = weather_data[:, :, 0]
            active_weather = weather_data[:, :, 1]

            displayed_weather_embed = self.weather_embedder(displayed_weather)
            active_weather_embed = self.weather_embedder(active_weather)

            # Collect all the Tensors we need to glue together
            tensors_to_concat = [numerical_data, boolean_data, action_embed_p1, cond_subaction_embed_p1, cond_card_embed_p1,
                                 proj_actions_embed_p1, action_embed_p2, cond_subaction_embed_p2, cond_card_embed_p2,
                                 proj_actions_embed_p2, p1_char_embed, p2_char_embed, displayed_weather_embed, active_weather_embed]

            # Concatenate along the last dimension (features)
            combined_tensor = torch.cat(tensors_to_concat, dim=-1)  # Shape: [batch_size, seq_len, total_feature_num]

            # Forward propagate LSTM
            _, (hidden, cell) = self.lstm(combined_tensor, self.last_hidden) # If hidden isn't being reused, last_hidden is None, so we get default zero-init.

            # Dropout for hidden and cell
            hidden = self.drop(hidden)

            # Save hidden for next run
            if self.reuse_hidden:
                self.last_hidden = (hidden, cell)

            return hidden, cell, p1_char_embed, p2_char_embed

    # ---------------------------
    # |     Shared Decoder      | -------------------------------------------------------------------------------------
    # ---------------------------
    class SharedDecoder(nn.Module):
        """
        Shared Decoder, can also be considered the "Base" Decoder across all heads.
        Takes previous/initial input as hidden and the hidden/cell states of the Encoder
        Outputs new hidden state for each timestamp.
        """
        def __init__(self):
            super(SharedDecoder, self).__init__()
            # Expects input shape of [batch_size, 1, hidden_size] (Expects shared_out, not button inputs)
            self.lstm = nn.LSTM(input_size=LSTM_HIDDEN_SIZE, hidden_size=LSTM_HIDDEN_SIZE, num_layers=LSTM_LAYERS, batch_first=True,
                                dropout=LSTM_DROPOUT_RATE)

            self.drop = nn.Dropout(LSTM_DROPOUT_RATE)

        def forward(self, input, hidden):
            # input: [batch, 1, hidden_dim], hidden: (h,c) tuple
            # Simple pass-through for general processing for the heads.
            out, (h_new, c_new) = self.lstm(input, hidden)

            h_new = self.drop(h_new)

            return out, (h_new, c_new)

    # ---------------------------
    # |      Expert Head        | -------------------------------------------------------------------------------------
    # ---------------------------
    class ExpertHead(nn.Module):
        """
        "Expert Head" equipped with its own LSTM and the final FC layer.
        Each is intended to have control over it's domain (Neutral, Combos, Oki, Pressure etc.)
        Takes the shared_output of the SharedDecoder, processes it further, and then maps it to the expected output
        size of 10 buttons.
        """
        def __init__(self):
            super(ExpertHead, self).__init__()
            self.lstm = nn.LSTM(input_size=LSTM_HIDDEN_SIZE, hidden_size=LSTM_HIDDEN_SIZE,
                                num_layers=LSTM_LAYERS_EXPERT, batch_first=True, dropout=LSTM_DROPOUT_RATE)

            # Map LSTM output to button input logits
            self.fc = nn.Linear(in_features=LSTM_HIDDEN_SIZE, out_features=LSTM_OUTPUT_SIZE)

            self.drop = nn.Dropout(LSTM_DROPOUT_RATE)

        def forward(self, input, hidden):
            # input: [GROUP_SIZE, 1 , hidden_dim]
            # Note that the first dim is GROUP_SIZE, not batch_size!
            out, hidden = self.lstm(input,hidden)

            out = self.drop(out)

            # Map to button output size
            logits = self.fc(out) # [group_size, 1, output_dim]
            return logits, hidden

    # ---------------------------
    # |    Multi-Head Decoder   | -------------------------------------------------------------------------------------
    # ---------------------------
    class MultiHeadDecoder(nn.Module):
        """
        Multi-Head "parent" Decoder. Owns and manages the Shared Decoder and all of the heads.
        """
        def __init__(self):
            super(MultiHeadDecoder, self).__init__()
            # Shared decoder across all experts (for basics like basic decoding, spacial awareness etc.)
            self.shared_decoder = SharedDecoder()

            # Dictionary of expert heads for individual game phases
            # Keys are the tag values (as strings), values are the expert heads
            self.expert_tag_list = EXPERT_TAGS_LIST
            self.default_expert = DEFAULT_EXPERT
            self.expert_heads = nn.ModuleDict({
                str(tag): ExpertHead() for tag in self.expert_tag_list
            })
            self.expert_hidden = {}

            # Projection to magically infuse Character Information
            self.char_projector = nn.Linear(LSTM_HIDDEN_SIZE + CHARACTER_EMBEDDINGS_DIM*2, LSTM_HIDDEN_SIZE)

        def assign_samples_experts(self, expert_tags):
            # First: Assign every sample to the default expert. -------------------------------------------------------
            batch_size = expert_tags.size(0)
            assignments = torch.full((batch_size,), fill_value=self.default_expert, dtype=expert_tags.dtype,device=expert_tags.device)

            # Iterate over each expert tag. Check across the entire batch simultaneously. -----------------------------
            # Update expert tag assignment via. boolean mask.
            for expert_tag in self.expert_tag_list:
                # Note that it's first come first serve: Expert is only updated if current is default AND
                # at least one of the tags match expert_tag.
                mask = (assignments == self.default_expert) & (expert_tags == expert_tag).any(dim=1)
                assignments[mask] = expert_tag

            # Create a mapping from expert_tags to the individual, assigned sample IDs --------------------------------
            # E.g. {8 -> [0,3,5,6,7,9,12,20]}
            expert_to_indices = {}
            for expert_tag in self.expert_tag_list:
                # Vectorized Index Extraction (Giga Speed Tensor Operation) -> 1D tensor of indices
                idx = (assignments == expert_tag).nonzero(as_tuple=False).squeeze(1)
                # If the resulting tensor idx has any elements, assigns idx to the key corresponding to the expert.
                # Results in a dictionary that maps each expert tag to either a tensor of indices or None.
                expert_to_indices[str(expert_tag)] = idx if idx.numel() > 0 else None

            return expert_to_indices

        def init_expert_hidden(self, expert_to_indices, only_init_used=True):
            # Creates a mapping of expert_tag to their hidden tuple (h,c) ---------------------------------------------
            # only_init_used: If True, this function will cause only the used expert_heads (with assigned samples) to reset.
            #                  Everything else is assigned "None".
            #                  In a live inference scenario it's notable that we only use the tags of the LAST frame.
            #                  So only one expert will be needed. During training with huge batches however, more come into play.
            for key in self.expert_heads.keys():
                indices = expert_to_indices[key]
                if (not only_init_used) or (indices is not None and indices.numel() > 0):
                    h0 = torch.zeros(LSTM_LAYERS_EXPERT, indices.numel(), LSTM_HIDDEN_SIZE, device=DEVICE)
                    c0 = torch.zeros(LSTM_LAYERS_EXPERT, indices.numel(), LSTM_HIDDEN_SIZE, device=DEVICE)
                    self.expert_hidden[key] = (h0, c0)
                else:
                    self.expert_hidden[key] = None

        def pass_through_experts(self, shared_out, expert_to_indices, batch_size, step_output_dtype):
            # Container for THIS timestep's button outputs. Expert button outs are added in here.
            step_output = torch.zeros(batch_size, 1, LSTM_OUTPUT_SIZE, device=DEVICE, dtype=step_output_dtype)

            # For each expert head, process the samples assigned to that expert
            # and embed them into the step_output expert-by-expert
            for key, indices in expert_to_indices.items():
                # Skip expert in case no samples are assigned to it
                if indices is None or indices.numel() == 0:
                    continue

                # Select expert + that expert's hidden state
                expert_head = self.expert_heads[key]
                h_group, c_group = self.expert_hidden[key]

                # Pass through expert head
                expert_out, new_hidden = expert_head(shared_out[indices], (h_group, c_group))

                # Update expert's hidden state.
                self.expert_hidden[key] = new_hidden

                # Place the expert's output into the positions corresponding to the expert.
                step_output[indices] = expert_out

            return step_output

        def forward_sequence(self, x, hidden, seq_length, expert_to_indices, batch_size):
            # Initialize hidden states for each expert head based on group size ---------------------------------------
            # In a sequence scenario, ALWAYS reset expert hiddens since context is unpredictable.
            self.init_expert_hidden(expert_to_indices, only_init_used=True)

            # Start of decoding loop ----------------------------------------------------------------------------------
            outputs = [] # Final output container
            step_output_dtype = torch.float16 if USE_MIXED_PRECISION else torch.float32
            for t in range(seq_length):
                # Push current input x and the hidden/cell states from previous timestep (or Encoder) through Decoder
                shared_out, shared_hidden = self.shared_decoder(x, hidden)  # shared_out: [batch_size, 1, hidden_size]
                # (!!!) Update hidden state for next iteration: (h,c)
                hidden = shared_hidden

                # Pass shared_out through expert heads
                step_output = self.pass_through_experts(shared_out = shared_out,
                                                        expert_to_indices=expert_to_indices,
                                                        batch_size=batch_size,step_output_dtype=step_output_dtype)

                # Append finished step_output to outputs
                outputs.append(step_output)

                # Use the predicted output as the next input (for next timestep prediction)
                x = shared_out
            # ---------------------------------------------------------------------------------------------------------

            # Concatenate the tensors along the sequence dimension
            outputs = torch.cat(outputs, dim=1)  # shape: [batch, seq_length, output_dim]
            return outputs, shared_out, hidden

        def forward_step(self, x, hidden, expert_to_indices, batch_size, init_experts):
            # Forward function where we "step" through the decoder instead of doing the whole sequence in one go.
            # Used for live inference so the game doesn't momentarily pause, spreading the load to each frame instead.
            if init_experts:
                # Is TRUE in case we got the encoder hidden.
                self.init_expert_hidden(expert_to_indices, only_init_used=True)

            step_output_dtype = torch.float16 if USE_MIXED_PRECISION else torch.float32

            # Push current input x and the hidden/cell states from previous timestep (or Encoder) through Decoder
            shared_out, shared_hidden = self.shared_decoder(x, hidden)  # shared_out: [batch_size, 1, hidden_size]

            # Pass shared_out through expert heads
            # Shape: [1,1,buttons_len]
            step_output = self.pass_through_experts(shared_out=shared_out,
                                                    expert_to_indices=expert_to_indices,
                                                    batch_size=batch_size,
                                                    step_output_dtype=step_output_dtype)

            return step_output, shared_out, shared_hidden

        def forward(self, x, hidden, seq_length, expert_tags, step_mode=False, is_encoder_hidden=True, p1_char_embed=None, p2_char_embed=None):
            """
            x: initial input to the decoder, shape [batch_size, 1, hidden_size] (e.g. last shared_out)
            hidden: hidden and cell state from the encoder, both shape [num_layers, batch_size, hidden_size]
            seq_length: The number of timesteps to predict into the future
            expert_tags: Tags of each sample, Tensor of shape [batch, tag_amount]
            """
            # --- INFUSE CHARACTER INFO INTO ENCODER HIDDEN -----------------------------------------------------------
            # Infuse character info when encoder isn't being skipped (so we get an encoder hidden for starters)
            if is_encoder_hidden:
                p1_char = p1_char_embed[:, 0, :]  # [batch_size, char_dim]
                p2_char = p2_char_embed[:, 0, :]

                p1_char_expanded = p1_char.expand(hidden[0].size(0), -1, -1)
                p2_char_expanded = p2_char.expand(hidden[0].size(0), -1, -1)

                # Condition encoder hidden to characters using magic
                # [num_layers, batch_size, hidden_size + embed_dim*2]
                fused_hidden = torch.cat([hidden[0], p1_char_expanded, p2_char_expanded],dim=-1)
                projected_hidden = self.char_projector(fused_hidden)
                hidden = (projected_hidden, hidden[1])  # Pass it & Pray this shit somehow works

            # Determine expert assignments per-sample + assign experts to their samples -------------------------------
            expert_to_indices = self.assign_samples_experts(expert_tags)

            # --- DECODER CALL (STEP/SEQUENCE) ------------------------------------------------------------------------
            if step_mode:
                # "Step" through decoder. Used for live inference.
                currently_used_expert = next((k for k, v in expert_to_indices.items() if v is not None), None) # Finds key that doesn't point to "None"

                return self.forward_step(x, hidden, expert_to_indices, expert_tags.size(0), init_experts=is_encoder_hidden), currently_used_expert
            else:
                # Return a long sequence. Used for training.
                return self.forward_sequence(x, hidden, seq_length, expert_to_indices, expert_tags.size(0)), None # Placeholder for used expert head

    # ---------------------------
    # |  Parent Seq2Seq Model   | -------------------------------------------------------------------------------------
    # ---------------------------
    class Seq2Seq(nn.Module):
        def __init__(self, encoder, decoder, remember_last_shared_out=False):
            super(Seq2Seq, self).__init__()
            self.encoder = encoder
            self.decoder = decoder

            # remember_last_shared_out saves the last shared_out and uses it as input next time.
            # Useful for live-gameplay, as it remembers the last decoded state.
            self.last_shared_out = None
            self.remember_last_shared_out = remember_last_shared_out

            self.last_hidden = None # (h,c)
            self.last_char_p1_embed = None
            self.last_char_p2_embed = None

        def forward(self, x, seq_length, expert_tags=None, pass_encoder_state=True):
            # --- ENCODER ---------------------------------------------------------------------------------------------
            hidden, cell, char_p1_embed, char_p2_embed = self.encoder(x)

            if pass_encoder_state:
                self.last_hidden = (hidden, cell)

            self.last_char_p1_embed = char_p1_embed
            self.last_char_p2_embed = char_p2_embed

            # --- DETERMINE DECODER INPUT -----------------------------------------------------------------------------
            if self.remember_last_shared_out and self.last_shared_out is not None:
                decoder_input = self.last_shared_out
            else:
                # If there's no memory, pass it a special out-of-bounds array of -1
                batch_size = x["numerical_features"].size(0)
                # [batch_size, 1, hidden_size]
                decoder_input = torch.full((batch_size, 1, LSTM_HIDDEN_SIZE), fill_value=-1.0, device=DEVICE)

            # --- DECODER ---------------------------------------------------------------------------------------------
            # "Remember last out" is the flag we use to determine if we are in live mode (stepping through decoder frame by frame) or sequence mode.
            decoder_output, expert_head = self.decoder(x=decoder_input,
                                              hidden=self.last_hidden,
                                              seq_length=seq_length,
                                              step_mode=self.remember_last_shared_out,
                                              expert_tags=expert_tags,
                                              p1_char_embed=self.last_char_p1_embed,
                                              p2_char_embed=self.last_char_p2_embed,
                                              is_encoder_hidden=pass_encoder_state)

            output, shared_out, hidden = decoder_output # Unpack

            # Remember this hidden (Gets overwritten by encoder in seq mode, but necessary for step)
            self.last_hidden = hidden

            # Pass the most recent shared out back in
            if self.remember_last_shared_out:
                self.last_shared_out = shared_out

            return output, expert_head

    # -----------------------------------------------------------------------------------------------------------------

    if use_existing:
        MODEL_PATH = MODEL_SAVE_LOCATION / model_folder_name / model_name
        if MODEL_PATH.is_file():
            logger.info("Loading Saved Model:"+str(MODEL_PATH))

            # Create new, fresh model
            loaded_model = Seq2Seq(Encoder(reuse_hidden=encoder_reuse_hidden), MultiHeadDecoder(), remember_last_shared_out=remember_last_shared_out)

            # Load checkpoint
            loaded_checkpoint = torch.load(f=MODEL_PATH, weights_only=False, map_location=torch.device(DEVICE))

            # Get state_dict from checkpoint
            state_dict = loaded_checkpoint["model_state_dict"]

            # Attempt loading directly, 1:1
            try:
                loaded_model.load_state_dict(state_dict)
            except RuntimeError as e:
                # >>> Most common error is a new proj_action_id, try porting older model to new dim <<<
                msg = str(e)
                key  = "encoder.action_embedder.proj_action_embedding.weight"
                if f"size mismatch for {key }" in msg:
                    logger.warning(f"CAUGHT MISMATCH FOR `{key}`, ATTEMPTING PORT...")

                    # Grab old and new shapes
                    old_weight = state_dict[key]  # [old_N, D]
                    new_weight = loaded_model.state_dict()[key] # [N_new, D]
                    N_old, D_old = old_weight.shape
                    N_new, D_new = new_weight.shape
                    assert D_old == D_new, "Embed Dims must match!!"

                    # Build a "ported" weight tensor
                    ported = torch.empty_like(new_weight)
                    with torch.no_grad():
                        # copy existing rows
                        ported[:N_old] = old_weight

                        # init the extra row(s): Currently just using mean of old
                        if N_new > N_old:
                            mean_vec = old_weight.mean(dim=0, keepdim=True)  # [1, D]
                            ported[N_old:] = mean_vec.repeat(N_new - N_old, 1)

                    # Overwrite in state_dict
                    state_dict[key] = ported

                    # Retry loading
                    loaded_model.load_state_dict(state_dict)
                    logger.info("Successfully ported old model.")
                else:
                    # Some other error happened
                    raise

            loaded_model.to(device)
            return loaded_model
        else:
            logger.error("ERROR: Requested Saved Model does not exist! Aborting...")
            logger.error("Checked for: "+str(MODEL_PATH))
            exit()
    else:
        logger.info("Returning New Model...")
        return Seq2Seq(Encoder(reuse_hidden=encoder_reuse_hidden), MultiHeadDecoder(), remember_last_shared_out=remember_last_shared_out).to(device)
