arch=R50
score=Energy
python energy_training.py \
 --arch ${arch} --score ${score} --in_data ImageNet --out_data iNaturalist

arch=R50
score=Energy
python energy_training.py \
 --arch ${arch} --supcon --model_path ./save/ImageNet/${arch}/supcon/supcon-linear.pth \
 --score ${score} --in_data ImageNet --out_data iNaturalist

arch=ViT
score=Energy
python energy_training.py \
 --arch ${arch} --score ${score} --in_data ImageNet --out_data iNaturalist

arch=R50
score=ReAct
python energy_training.py \
 --arch ${arch} --score ${score} --in_data ImageNet --out_data iNaturalist

arch=MNet
score=ReAct
python energy_training.py \
 --arch ${arch} --score ${score} --in_data ImageNet --out_data iNaturalist
