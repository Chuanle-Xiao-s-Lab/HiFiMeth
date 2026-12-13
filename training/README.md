# Training HiFiMeth Models

The training procedure is identical for the CpG, CHG, and CHH models. Here, we use the CpG model as an example. To train the CHG or CHH model, adjust the sequence context, input datasets, and output filenames accordingly.

In our experiments, the models typically converge after the first epoch. Nevertheless, we train each model for three epochs and compare the performance of the three resulting checkpoints to verify convergence. To reduce computational overhead, we do not evaluate the models on the training or test datasets or record the corresponding dataset-level losses during training, as these operations would substantially increase the training time.

## Reference Genome Alignment

Align the HiFi reads in each BAM file to their respective reference genomes using `pbmm2`. First, index each reference genome, and then generate a coordinate-sorted BAM file:

```shell
pbmm2 index --preset CCS communis.fa communis.fa.mmi
pbmm2 align --preset CCS -j 48 --sort communis.fa.mmi communis.bam communis.pbmm2.bam
pbmm2 index --preset CCS miltiorrhiza.fa miltiorrhiza.fa.mmi
pbmm2 align --preset CCS -j 48 --sort miltiorrhiza.fa.mmi miltiorrhiza.bam miltiorrhiza.pbmm2.bam
pbmm2 index --preset CCS patens.fa patens.fa.mmi
pbmm2 align --preset CCS -j 48 --sort patens.fa.mmi patens.bam patens.pbmm2.bam
pbmm2 index --preset CCS tuberosum.fa tuberosum.fa.mmi
pbmm2 align --preset CCS -j 48 --sort tuberosum.fa.mmi tuberosum.bam tuberosum.pbmm2.bam
pbmm2 index --preset CCS GRCh38.fa GRCh38.fa.mmi
pbmm2 align --preset CCS -j 48 --sort GRCh38.fa.mmi hg002.bam hg002.pbmm2.bam
```

## Extract Training Features

Extract the nucleotide sequence and base kinetic signals from each aligned BAM file. The kinetic features include interpulse duration (IPD) and pulse width (PW) on both strands, represented by the `fi` (forward IPD), `ri` (reverse IPD), `fp` (forward PW), and `rp` (reverse PW) BAM tags.

The following commands generate a binary `.features` file and a corresponding `.offsets` file for each dataset:

```shell
python extract_bam_train_features.py --reference communis.fa --bam communis.pbmm2.bam --output_prefix communis
python extract_bam_train_features.py --reference miltiorrhiza.fa --bam miltiorrhiza.pbmm2.bam --output_prefix miltiorrhiza
python extract_bam_train_features.py --reference patens.fa --bam patens.pbmm2.bam --output_prefix patens
python extract_bam_train_features.py --reference tuberosum.fa --bam tuberosum.pbmm2.bam --output_prefix tuberosum
python extract_bam_train_features.py --reference GRCh38.fa --bam hg002.pbmm2.bam --output_prefix hg002
```

## Convert BS-seq Coverage Files to BED-like Format

Convert the BS-seq-derived genome-wide methylation coverage files (`.cov`) from 1-based coordinates to 0-based, half-open BED-like coordinates:

```shell
hifimeth cpg-cov2bed communis.fa communis.CpG.cov communis.CpG.bed
hifimeth cpg-cov2bed miltiorrhiza.fa miltiorrhiza.CpG.cov miltiorrhiza.CpG.bed
hifimeth cpg-cov2bed patens.fa patens.CpG.cov patens.CpG.bed
hifimeth cpg-cov2bed tuberosum.fa tuberosum.CpG.cov tuberosum.CpG.bed
hifimeth cpg-cov2bed GRCh38.fa hg002.CpG.cov hg002.CpG.bed
```

## Select High-Confidence Genomic Sites

For CpG model training, select genomic sites with a BS-seq read depth of at least 10. Sites with a methylation frequency of at least 95% are assigned positive reference labels (methylated), whereas sites with a methylation frequency of at most 5% are assigned negative reference labels (unmethylated). Sites that do not meet these criteria are excluded.

In the BED-like files, column 4 contains the methylation frequency (expressed as a percentage), and columns 5 and 6 contain the numbers of methylated and unmethylated reads, respectively.

```shell
awk '$5+$6>=10 && ($4>=95 || $4<=5)' communis.CpG.bed > communis.CpG.cg.bed
awk '$5+$6>=10 && ($4>=95 || $4<=5)' miltiorrhiza.CpG.bed > miltiorrhiza.CpG.cg.bed
awk '$5+$6>=10 && ($4>=95 || $4<=5)' patens.CpG.bed > patens.CpG.cg.bed
awk '$5+$6>=10 && ($4>=95 || $4<=5)' tuberosum.CpG.bed > tuberosum.CpG.cg.bed
awk '$5+$6>=10 && ($4>=95 || $4<=5)' hg002.CpG.bed > hg002.CpG.cg.bed
```

## Extract Training Samples

Extract read-level training samples from HiFi read positions aligned to the selected high-confidence genomic sites. Assign reference labels based on the corresponding BS-seq methylation frequencies:

```shell
python extract_train_samples.py --reference communis.fa --bismark communis.CpG.cg.bed --bam communis.pbmm2.bam --offset communis.offsets --output_prefix communis
python extract_train_samples.py --reference miltiorrhiza.fa --bismark miltiorrhiza.CpG.cg.bed --bam miltiorrhiza.pbmm2.bam --offset miltiorrhiza.offsets --output_prefix miltiorrhiza
python extract_train_samples.py --reference patens.fa --bismark patens.CpG.cg.bed --bam patens.pbmm2.bam --offset patens.offsets --output_prefix patens
python extract_train_samples.py --reference tuberosum.fa --bismark tuberosum.CpG.cg.bed --bam tuberosum.pbmm2.bam --offset tuberosum.offsets --output_prefix tuberosum
python extract_train_samples.py --reference GRCh38.fa --bismark hg002.CpG.cg.bed --bam hg002.pbmm2.bam --offset hg002.offsets --output_prefix hg002
```

## Merge Training Samples

```shell
python merge_samples.py . . cpg communis,miltiorrhiza,patens,tuberosum,hg002
```

The merged dataset consists of three files: `cpg.features`, `cpg.offsets`, and `cpg.samples`.

## Train the Model

Specify the paths to the merged feature, offset, and training sample files in `train.py`. For example, if training directly from the directory containing the merged files:

```python
features_path = "cpg.features"
offsets_path = "cpg.offsets"
train_sample_path = "cpg.samples"
```
Run the following command to train the CpG model using a k-mer size of 401 and save the model checkpoints to `cpg-models`:

```shell
python train.py --kmer_size 401 --model_dir cpg-models
```