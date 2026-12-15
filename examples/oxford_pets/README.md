# Example outside medical imaging: Oxford-IIIT Pet

Any dataset in the nnU-Net raw layout can be studied, including natural images. This example converts the
Oxford-IIIT Pet dataset (Parkhi et al., *Cats and dogs*, CVPR 2012; CC BY-SA 4.0) and compares a Shapley-guided
cell, adapters alone and an attention gate in the skip connections of a U-Net with an ImageNet-pretrained ResNet-34
encoder, which the application trains first.

```bash
mkdir -p /data/oxford-iiit-pet && cd /data/oxford-iiit-pet
curl -LO https://thor.robots.ox.ac.uk/datasets/pets/images.tar.gz
curl -LO https://thor.robots.ox.ac.uk/datasets/pets/annotations.tar.gz
tar xzf images.tar.gz && tar xzf annotations.tar.gz
python convert_pets.py /data/oxford-iiit-pet /data/oxford-iiit-pet/raw 160   # 7349 cases, split.json
iacstudio run pets_2d_smp.yaml
```

The converter writes every photo as a 2D case with three channels (R, G, B; one NIfTI file each, slice axis 2),
resized to 160 x 160, with the label 1 for the pet (trimap classes "pet" and "border") and 0 for the background. The
split uses the official test list (3669 images) and divides the official trainval list 80/20 into training and
validation images. The whole study takes about one hour on one RTX 3090.

On this reference (test Dice 0.943) none of the modules improved the Dice: Shapley-guided cell -0.005, adapters
only -0.005, attention gate -0.001 (paired over the 3669 test images).
