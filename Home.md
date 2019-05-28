
**Please feel free to pull a request.**

https://github.com/USTC-Video-Understanding/I3D_Finetune

inp: 					torch.Size([2, 3, 64, 112, 112])
conv3d_1a_7x7: 				torch.Size([2, 64, 32, 56, 56])
lat_maxPool3d_1_1_3x3: 			torch.Size([2, 64, 16, 56, 56])
lat_conv3d_1_1: 			torch.Size([2, 64, 16, 56, 56])
maxPool3d_2a_3x3: 			torch.Size([2, 64, 32, 28, 28])
conv3d_2b_1x1: 				torch.Size([2, 64, 32, 28, 28])
conv3d_2c_3x3: 				torch.Size([2, 192, 32, 28, 28])
lat_maxPool3d_1_2_3x3: 			torch.Size([2, 192, 16, 28, 28])
lat_conv3d_1_2: 			torch.Size([2, 192, 16, 28, 28])
maxPool3d_3a_3x3: 			torch.Size([2, 192, 32, 14, 14])
mixed_3b: 				torch.Size([2, 256, 32, 14, 14])
mixed_3c: 				torch.Size([2, 480, 32, 14, 14])
lat_maxPool3d_1_3_3x3: 			torch.Size([2, 480, 16, 14, 14])
lat_conv3d_1_3: 			torch.Size([2, 480, 16, 14, 14])
maxPool3d_4a_3x3: 			torch.Size([2, 480, 32, 7, 7])
mixed_4b: 				torch.Size([2, 512, 32, 7, 7])
mixed_4c: 				torch.Size([2, 512, 32, 7, 7])
mixed_4d: 				torch.Size([2, 512, 32, 7, 7])
mixed_4e: 				torch.Size([2, 528, 32, 7, 7])
mixed_4f: 				torch.Size([2, 832, 32, 7, 7])
lat_maxPool3d_1_4_3x3: 			torch.Size([2, 832, 16, 7, 7])
lat_conv3d_1_4: 			torch.Size([2, 832, 16, 7, 7])
maxPool3d_5a_2x2: 			torch.Size([2, 832, 32, 4, 4])
mixed_5b: 				torch.Size([2, 832, 32, 4, 4])
mixed_5c: 				torch.Size([2, 1024, 32, 4, 4])

l2_conv3d_1a_7x7: 			torch.Size([2, 64, 16, 56, 56])
lat_maxPool3d_2_1_3x3: 			torch.Size([2, 64, 8, 56, 56])
lat_conv3d_2_1: 			torch.Size([2, 64, 8, 56, 56])
torch.cat((out_1_lateral, out), 2): 	torch.Size([2, 64, 32, 56, 56])
l2_maxPool3d_2a_3x3: 			torch.Size([2, 64, 32, 28, 28])
l2_conv3d_2b_1x1: 			torch.Size([2, 64, 32, 28, 28])
l2_conv3d_2c_3x3: 			torch.Size([2, 192, 32, 28, 28])
lat_maxPool3d_2_2_3x3: 			torch.Size([2, 192, 16, 28, 28])
out2_2_lateral: 			torch.Size([2, 192, 16, 28, 28])
torch.cat((out_2_lateral, out), 2): 	torch.Size([2, 192, 48, 28, 28])
l2_maxPool3d_3a_3x3: 			torch.Size([2, 192, 48, 14, 14])
l2_mixed_3b: 				torch.Size([2, 256, 48, 14, 14])
l2_mixed_3c: 				torch.Size([2, 480, 48, 14, 14])
out2_3_lateral:				torch.Size([2, 480, 24, 14, 14])
lat_conv3d_2_3: 			torch.Size([2, 480, 24, 14, 14])
torch.cat((out_3_lateral, out), 2): 	torch.Size([2, 480, 64, 14, 14])
l2_maxPool3d_4a_3x3: 			torch.Size([2, 480, 64, 7, 7])
mixed_4b: 				torch.Size([2, 512, 64, 7, 7])
mixed_4c: 				torch.Size([2, 512, 64, 7, 7])
mixed_4d: 				torch.Size([2, 512, 64, 7, 7])
mixed_4e: 				torch.Size([2, 528, 64, 7, 7])
mixed_4f: 				torch.Size([2, 832, 64, 7, 7])
lat_maxPool3d_2_4_3x3: 			torch.Size([2, 832, 32, 7, 7])
lat_conv3d_2_4: 			torch.Size([2, 832, 32, 7, 7])
torch.cat((out_4_lateral, out), 2): 	torch.Size([2, 832, 80, 7, 7])
l2_maxPool3d_5a_2x2: 			torch.Size([2, 832, 80, 4, 4])
mixed_5b: 				torch.Size([2, 832, 80, 4, 4])
mixed_5c: 				torch.Size([2, 1024, 80, 4, 4])

conv3d_1a_7x7: 				torch.Size([2, 64, 8, 56, 56])
lat_maxPool3d_4_1_3x3: 			torch.Size([2, 64, 8, 56, 56])
lat_conv3d_4_1: 			torch.Size([2, 64, 4, 56, 56])
torch.cat((out2_1_lateral, out), 2): 	torch.Size([2, 64, 16, 56, 56])
maxPool3d_2a_3x3: 			torch.Size([2, 64, 16, 28, 28])
conv3d_2b_1x1: 				torch.Size([2, 64, 16, 28, 28])
conv3d_2c_3x3: 				torch.Size([2, 192, 16, 28, 28])
lat_maxPool3d_4_2_3x3: 			torch.Size([2, 192, 8, 28, 28])
lat_conv3d_4_2: 			torch.Size([2, 192, 8, 28, 28])
torch.cat((out2_2_lateral, out), 2): 	torch.Size([2, 192, 32, 28, 28])
maxPool3d_3a_3x3: 			torch.Size([2, 192, 32, 14, 14])
mixed_3b: 				torch.Size([2, 256, 32, 14, 14])
mixed_3c: 				torch.Size([2, 480, 32, 14, 14])
lat_maxPool3d_4_3_3x3: 			torch.Size([2, 480, 16, 14, 14])
lat_conv3d_4_3: 			torch.Size([2, 480, 16, 14, 14])
torch.cat((out2_3_lateral, out), 2): 	torch.Size([2, 480, 16, 14, 14])
maxPool3d_4a_3x3_16: 			torch.Size([2, 480, 56, 7, 7])
mixed_4b: 				torch.Size([2, 512, 56, 7, 7])
mixed_4c: 				torch.Size([2, 512, 56, 7, 7])
mixed_4d: 				torch.Size([2, 512, 56, 7, 7])
mixed_4e: 				torch.Size([2, 528, 56, 7, 7])
mixed_4f: 				torch.Size([2, 832, 56, 7, 7])
lat_maxPool3d_4_4_3x3: 			torch.Size([2, 832, 28, 7, 7])
lat_conv3d_4_4: 			torch.Size([2, 832, 28, 7, 7])
out2_4_lateral: 			torch.Size([2, 832, 88, 7, 7])
l4_maxPool3d_5a_2x2: 			torch.Size([2, 832, 88, 4, 4])
mixed_5b: 				torch.Size([2, 832, 88, 4, 4])
mixed_5c: 				torch.Size([2, 1024, 88, 4, 4])

l8_conv3d_1a_7x7: 			torch.Size([2, 64, 4, 56, 56])
conv3d_1a_7x7: 				torch.Size([2, 64, 8, 56, 56])
maxPool3d_2a_3x3: 			torch.Size([2, 64, 8, 28, 28])
conv3d_2b_1x1: 				torch.Size([2, 64, 8, 28, 28])
conv3d_2c_3x3: 				torch.Size([2, 192, 8, 28, 28])
torch.cat((out4_2_lateral, out), 2): 	torch.Size([2, 192, 16, 28, 28])
maxPool3d_3a_3x3: 			torch.Size([2, 192, 16, 14, 14])
mixed_3b: 				torch.Size([2, 256, 16, 14, 14])
mixed_3c: 				torch.Size([2, 480, 16, 14, 14])
torch.cat((out4_3_lateral, out), 2): 	torch.Size([2, 480, 32, 14, 14])
l8_maxPool3d_4a_3x3:			torch.Size([2, 480, 32, 7, 7])
mixed_4b: 				torch.Size([2, 512, 32, 7, 7])
mixed_4c: 				torch.Size([2, 512, 32, 7, 7])
mixed_4d: 				torch.Size([2, 512, 32, 7, 7])
mixed_4e: 				torch.Size([2, 528, 32, 7, 7])
mixed_4f: 				torch.Size([2, 832, 32, 7, 7])
torch.cat((out4_4_lateral, out), 2): 	torch.Size([2, 832, 60, 7, 7])
l8_maxPool3d_5a_2x2: 			torch.Size([2, 832, 60, 4, 4])
mixed_5b: 				torch.Size([2, 832, 60, 4, 4])
mixed_5c: 				torch.Size([2, 1024, 60, 4, 4])

out_1: 					torch.Size([2, 1024, 32, 4, 4])
out_2: 					torch.Size([2, 1024, 80, 4, 4])
out_4: 					torch.Size([2, 1024, 88, 4, 4])
out: 					torch.Size([2, 1024, 60, 4, 4])


AdaptiveAvgPool3d: 			torch.Size([3, 1024, 1, 1, 1])
out_1.view(-1, out_1.size(1)): 		torch.Size([3, 1024])
AdaptiveAvgPool3d: 			torch.Size([3, 1024, 1, 1, 1])
out_2.view(-1, out_2.size(1)): 		torch.Size([3, 1024])
AdaptiveAvgPool3d: 			torch.Size([3, 1024, 1, 1, 1])
out_4.view(-1, out_4.size(1)): 		torch.Size([3, 1024])
AdaptiveAvgPool3d: 			torch.Size([3, 1024, 1, 1, 1])
out.view(-1, out.size(1)): 		torch.Size([3, 1024])
out: 					torch.Size([3, 4096])
out: 

   


**Note: ActivityNet v1.3, Kinetics-600, Moments in time, AVA will be used at [ActivityNet challenge 2018](http://activity-net.org/challenges/2018/)**

## Video Classification
Dataset | Paper | Website | Category | #Examples |#Classes | Duration | Organizer | SOTA performance
--------|-------|---------|----------|-----------|---------|----------|-----------|-----------------
UCF101  | [PDF][p1] | [Link][l1] | human action | 13,320 | 101 | <10s | UCF | 98% (DeepMind I3D)
HMDB51  | [PDF][p2] | [Link][l2] | human action | 6,766 | 51 | <10s | Brown | 80.7% (DeepMind I3D)
**ActivityNet v1.3**| [PDF][p8] | [Link][l8] | human activities | ~20,000 | 200 | - | ActivityNet | 8.83% err (iBUG)
**Charades** | [PDF][p4] | [Link][l4] | daily human activities | 9,848 | 157 | - | AI2 | 0.3441 mAP (DeepMind I3D)
**Kinetics** | [PDF][p3] | [Link][l3] | human action | ~500,000 | 600 |  10s  | DeepMind  | -
Sports-1M | [PDF][p5] | [Link][l5] | sports | ~1 million | 478 | 5m36s | Google & Stanford | -
YouTube-8M | [PDF][p6] | [Link][l6] | visual contents | ~7 million | 4716 | 120-500s | Google Cloud | 85% GAP (WILLOW)
FCVID | [PDF][p9] | [Link][l9] | visual contents |  91,223 | 239 | 100s+ | Fudan-Columbia | - 
Something-Something | [PDF][p10] | [Link][l10] | action with objects |  108,499 | 174 | ~4s | TwentyBN | - 
**Moments in Time** | [PDF][p7] | [Link][l7] | action or activity | ~1 million | 339 | 3s | MIT-IBM Watson | -
SLAC | [arXiv][p11] | [Link][l11] | recognition and localization | 520K | 200 | ~30.6s | MIT and Facebook | - 
MTSVRC|
youtube-boundingboxes|

## Temporal Action Detection
Dataset | Paper | Website | #Examples | Organizer | SOTA performance
--------|-------|---------|-----------|-----------|-----------------
THUMOS2014 | [PDF][t1] | [Link][d1] | 9.682 | UCF| -
ActivityNet(v1.3) | [PDF][p8] | [Link][l8] | ~20,000 | ActivityNet| 0.344(SJTU & Columbia )
Broad Video Highlights | - | [Link][d2] | 18000 | Baidu | -

## Spatio-temporally Localized Atomic Visual Actions
Dataset | Paper | Website | #Examples |  #Classes | Organizer | SOTA performance
--------|-------|---------|-----------|-----------|-----------|-----------------
**AVA** | [arXiv][s1] | [Link][t1] | 57.6k | 80 | Google & Berkeley| -

## Hand Gestures in Videos
Dataset | Paper | Website | #Examples |  #Classes | Organizer | SOTA performance
--------|-------|---------|-----------|-----------|-----------|-----------------
Jester | - | [Link][h1]  |  148,092  | 27 | TwentyBN | 95.34%(Ke Yang, NUDT_PDL)

## Video Captioning 
Dataset | Paper | Website | Context | #Examples | Organizer | SOTA performance
--------|-------|---------|----------|-----------|-----------|-----------------
MPII-MD |[PDF][v2]| [Link][c2] | movie | 68,337 clips with 68,375 sentences| MPII | -
MSR-VTT |[PDF][v1]| [Link][c1] | 20 categories| 10,000 clips wth 200,000 sentences| MSR | -
Charades |[PDF][p4]| [Link][l4] | human activity| 9,848 clips wth 27,847 sentences| AI2 | -
Densevid |[PDF][v3]| [Link][c3] | event | 20k clips and 100k sentences | Stanford, ActivityNet | -

## Video Question Answering 
Dataset | Paper | Website | Task | #Examples | Organizer | SOTA performance
--------|-------|---------|----------|-----------|-----------|-----------------
MovieQA |[PDF][q1]| [Link][a1] | question-answering in movies | 408 movies & 14944 QAs| UToronto | -
MarioQA |[PDF][q2]| [Link][a2] | reasoning events in game videos | 187,757 examples with 92,874 QAs| POSTECH | -


[p1]: http://crcv.ucf.edu/papers/UCF101_CRCV-TR-12-01.pdf
[l1]: http://crcv.ucf.edu/data/UCF101.php
[P2]: http://cbcl.mit.edu/publications/ps/Kuehne_etal_iccv11.pdf
[L2]: http://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/
[p3]: https://arxiv.org/abs/1705.06950
[l3]: https://deepmind.com/research/open-source/open-source-datasets/kinetics/
[p4]: https://link.springer.com/chapter/10.1007/978-3-319-46448-0_31
[l4]: http://allenai.org/plato/charades/
[p5]: http://cs.stanford.edu/people/karpathy/deepvideo/deepvideo_cvpr2014.pdf
[l5]: http://cs.stanford.edu/people/karpathy/deepvideo/
[p6]: https://arxiv.org/abs/1609.08675
[l6]: https://research.google.com/youtube8m/
[p7]: http://moments.csail.mit.edu/data/moments_paper.pdf
[l7]: http://moments.csail.mit.edu/
[p8]: https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Heilbron_ActivityNet_A_Large-Scale_2015_CVPR_paper.pdf
[l8]: http://activity-net.org/index.html
[p9]: https://arxiv.org/abs/1502.07209
[l9]: http://bigvid.fudan.edu.cn/FCVID/
[p10]: https://arxiv.org/abs/1706.04261
[l10]: https://www.twentybn.com/datasets/something-something
[p11]: https://arxiv.org/abs/1712.09374
[l11]: http://slac.csail.mit.edu/ 

[t1]: http://crcv.ucf.edu/papers/UCF101_CRCV-TR-12-01.pdf
[d1]: http://crcv.ucf.edu/THUMOS14/download.html
[d2]: http://ai.baidu.com/broad/introduction?dataset=video

[h1]: https://www.twentybn.com/datasets/jester

[s1]: https://arxiv.org/abs/1705.08421
[t1]: https://research.google.com/ava/index.html

[v1]: https://www.microsoft.com/en-us/research/wp-content/uploads/2016/06/cvpr16.msr-vtt.tmei_-1.pdf
[c1]: http://ms-multimedia-challenge.com/2017/
[v2]: https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Rohrbach_A_Dataset_for_2015_CVPR_paper.pdf
[c2]: https://www.mpi-inf.mpg.de/departments/computer-vision-and-multimodal-computing/research/vision-and-language/mpii-movie-description-dataset/
[v3]: https://arxiv.org/abs/1705.00754
[c3]: https://cs.stanford.edu/people/ranjaykrishna/densevid/

[q1]: http://movieqa.cs.toronto.edu/static/files/CVPR2016_MovieQA.pdf
[a1]: http://movieqa.cs.toronto.edu/home/
[q2]: https://arxiv.org/abs/1612.01669
[a2]: http://cvlab.postech.ac.kr/research/MarioQA/

