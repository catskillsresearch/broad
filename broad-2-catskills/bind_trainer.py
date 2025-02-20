def bind_trainer(diagnoses, diagnosis_mask, X_train_diagnosis, y_train_diagnosis, gene_covariance):
    def trainer():
        import wandb
        with wandb.init() as run:
            from set_random_seeds import set_random_seeds
            set_random_seeds()

            import torch
            torch.backends.cudnn.benchmark = run.config.cudnn_benchmark
            torch.set_float32_matmul_precision(run.config.float32_matmul_precision)

            dgn = run.config.diagnosis
            mask = diagnosis_mask[dgn]
            images, genes, genecov = X_train_diagnosis[dgn], y_train_diagnosis[dgn], gene_covariance
            run.name = f"genes_{run.config.diagnosis}_{run.config.precision}"   

            from ActualDataModule import ActualDataModule
            dm = ActualDataModule(images, genes, batch_size=run.config.batch_size)
            dm.prepare_data()
            
            from GeneEncoderDecoder import GeneEncoderDecoder
            model = GeneEncoderDecoder(lr=run.config.lr)

            import pytorch_lightning as pl
            pltrainer = pl.Trainer(
                precision=run.config.precision,
                max_epochs=run.config.max_epochs,
                logger=pl.loggers.WandbLogger(),
                enable_progress_bar=True,
                gradient_clip_val=0.5,  # Helps with FP16 stability
                #profiler="simple",
                #callbacks=[pl.callbacks.DeviceStatsMonitor()],  # New callback
            )
            pltrainer.fit(model, dm.train_dataloader())
            pltrainer.test(model, dm.test_dataloader())

    return trainer
