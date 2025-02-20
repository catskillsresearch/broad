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
            model = GeneEncoderDecoder(lr=run.config.lr, loss_function = run.config.loss_function)
            print("***************** MAX EPOCHS", run.config.max_epochs)
            print("***************** RUN DIR", wandb.run.dir)

            from lightning.pytorch import Trainer
            from lightning.pytorch.callbacks import EarlyStopping
            from lightning.pytorch.loggers import WandbLogger
            early_stop_callback = EarlyStopping(
                monitor="val_loss",      # metric to monitor
                min_delta=0.001,         # minimum change to qualify as an improvement
                patience=5,              # number of epochs with no improvement to wait before stopping
                verbose=True,            # log when early stopping is triggered
                mode="min"               # we want the metric to decrease
            )
            pltrainer = Trainer(
                precision=run.config.precision,
                max_epochs=run.config.max_epochs,
                logger=WandbLogger(),
                enable_progress_bar=True,
                gradient_clip_val=0.5,  # Helps with FP16 stability
                log_every_n_steps=1,
                callbacks=[early_stop_callback],  # add early stopping callback here
                #profiler="simple",
                #callbacks=[pl.callbacks.DeviceStatsMonitor()],  # New callback
            )
            pltrainer.fit(model, dm.train_dataloader(), dm.val_dataloader())
            pltrainer.test(model, dm.test_dataloader())

    return trainer
