from cnnClassifier import logger
from cnnClassifier.pipeline.data_ingestion import DataIngestionTrainingPipeline
from cnnClassifier.pipeline.prepare_base_model import PrepareBaseModelTrainingPipeline
from cnnClassifier.pipeline.model_trainer import ModelTrainingPipeline

STAGE_NAME = "Data Ingestion Stage"

try:
    logger.info(f">>> stage {STAGE_NAME} started <<<")
    obj = DataIngestionTrainingPipeline()
    obj.main()
    logger.info(f">>> stage {STAGE_NAME} completed <<<\n\nx=====x")
except Exception as e:
    logger.exception(e)
    raise e

STAGE_NAME = "Prepare Base Model"

try:
    logger.info(f"*********************")
    logger.info(f">>> stage {STAGE_NAME} started <<<")
    prepare_base_model = PrepareBaseModelTrainingPipeline()
    prepare_base_model.main()
    logger.info(f">>> stage {STAGE_NAME} completed <<<\n\nx=====x")
except Exception as e:
    logger.exception(e)
    raise e

STAGE_NAME = "Model Training"

try:
    logger.info(f"*********************")
    logger.info(f">>> stage {STAGE_NAME} started <<<")
    prepare_base_model = ModelTrainingPipeline()
    prepare_base_model.main()
    logger.info(f">>> stage {STAGE_NAME} completed <<<\n\nx=====x")
except Exception as e:
    logger.exception(e)
    raise e
