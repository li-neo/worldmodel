class Config:
    # Model Parameters
    LATENT_DIM = 64
    ACTION_DIM = 6
    HIDDEN_DIM = 256
    
    # Transformer Config
    TRANSFORMER_HEADS = 4
    TRANSFORMER_LAYERS = 4
    TRANSFORMER_D_MODEL = 256
    
    # Training Parameters
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    EPOCHS_VAE = 10
    EPOCHS_WM = 20
    EPOCHS_CONTROLLER = 10
    
    # Data Parameters
    IMG_SIZE = 64
    SEQ_LEN = 32
    
    # System
    DEVICE = "cuda" if False else "cpu" # Auto-detect in main logic usually
    SAVE_DIR = "./checkpoints"

config = Config()

