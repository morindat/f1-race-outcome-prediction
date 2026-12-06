.PHONY: all data build experiments plots clean

all: data build experiments plots

data:
	python -m f1seq.download --seasons 2023 2024

build:
	python -m f1seq.build

experiments:
	python -m f1seq.experiments --specs main_gru --suffix _g1 &
	python -m f1seq.experiments --specs arch_lstm seq_40 --suffix _g2 &
	python -m f1seq.experiments --specs arch_transformer seq_15 --suffix _g3 &
	python -m f1seq.experiments --specs arch_mlp_snapshot seq_5 no_tyre_pit --suffix _g4 &
	wait
	python -m f1seq.experiments --merge
	python -m f1seq.ensemble

plots:
	python -m f1seq.plots

clean:
	rm -rf data/processed/*.parquet outputs/metrics/*.csv outputs/figures/*.png
