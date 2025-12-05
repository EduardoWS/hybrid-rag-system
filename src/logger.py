import logging
import sys

class ProfessionalFormatter(logging.Formatter):
    """
    Custom formatter for professional, clean log output.
    Format: [YYYY-MM-DD HH:MM:SS] [LEVEL] Message
    """
    def format(self, record):
        # Create the timestamp
        record.asctime = self.formatTime(record, "%Y-%m-%d %H:%M:%S")
        
        # Format the message
        log_fmt = "[%(asctime)s] [%(levelname)-8s] %(message)s"
        formatter = logging.Formatter(log_fmt, datefmt="%Y-%m-%d %H:%M:%S")
        return formatter.format(record)

def setup_logger():
    """
    Configures the root logger to use the professional formatter.
    """
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Clear existing handlers
    if logger.handlers:
        logger.handlers.clear()
        
    # Create console handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ProfessionalFormatter())
    logger.addHandler(handler)
    
    # Suppress overly verbose libraries if needed
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("flashrank").setLevel(logging.WARNING) # Flashrank can be noisy with download bars
    
    return logger

# Initialize logger
logger = setup_logger()
