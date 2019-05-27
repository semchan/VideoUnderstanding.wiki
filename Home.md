
**Please feel free to pull a request.**

https://github.com/USTC-Video-Understanding/I3D_Finetune



    def forward(self, inp):
        # Preprocessing
        if self.debug ==1:
            print("inp:",inp.size())

        out = self.conv3d_1a_7x7(inp)
        if self.debug ==1:
            print("conv3d_1a_7x7:",out.size())

        out_1_lateral = self.lat_maxPool3d_1_1_3x3(out)
        if self.debug ==1:
            print("lat_maxPool3d_1_1_3x3:",out_1_lateral.size())
        out_1_lateral = self.lat_conv3d_1_1(out_1_lateral)
        if self.debug ==1:
            print("lat_conv3d_1_1:",out_1_lateral.size())
        # out_1_lateral = self.squeeze1_1(out_1_lateral)
        out = self.maxPool3d_2a_3x3(out)
        if self.debug ==1:
            print("maxPool3d_2a_3x3:",out.size())
        out = self.conv3d_2b_1x1(out)
        if self.debug ==1:
            print("conv3d_2b_1x1:",out.size())

        out = self.conv3d_2c_3x3(out)
        if self.debug ==1:
            print("conv3d_2c_3x3:",out.size())

        out_2_lateral = self.lat_maxPool3d_1_2_3x3(out)
        if self.debug ==1:
            print("lat_maxPool3d_1_2_3x3:",out_2_lateral.size())

        out_2_lateral = self.lat_conv3d_1_2(out_2_lateral)
        if self.debug ==1:
            print("lat_conv3d_1_2:",out_2_lateral.size())
        # out_2_lateral = self.squeeze1_2(out_2_lateral)

        out = self.maxPool3d_3a_3x3(out)
        if self.debug ==1:
            print("maxPool3d_3a_3x3:",out.size())

        out = self.mixed_3b(out)
        if self.debug ==1:
            print("mixed_3b:",out.size())

        out = self.mixed_3c(out)
        if self.debug ==1:
            print("mixed_3c:",out.size())
        out_3_lateral = self.lat_maxPool3d_1_3_3x3(out)
        if self.debug ==1:
            print("lat_maxPool3d_1_3_3x3:",out_3_lateral.size())

        out_3_lateral = self.lat_conv3d_1_3(out_3_lateral)
        if self.debug ==1:
            print("lat_conv3d_1_3:",out_3_lateral.size())

        # out_3_lateral = self.squeeze1_3(out_3_lateral)
        
        out = self.maxPool3d_4a_3x3(out)   
        if self.debug ==1:
            print("maxPool3d_4a_3x3:",out.size())

        out = self.mixed_4b(out)
        if self.debug ==1:
            print("mixed_4b:",out.size())

        out = self.mixed_4c(out)
        if self.debug ==1:
            print("mixed_4c:",out.size())

        out = self.mixed_4d(out)
        if self.debug ==1:
            print("mixed_4d:",out.size())

        out = self.mixed_4e(out)
        if self.debug ==1:
            print("mixed_4e:",out.size())

        out = self.mixed_4f(out)
        if self.debug ==1:
            print("mixed_4f:",out.size())

        out_4_lateral = self.lat_maxPool3d_1_4_3x3(out)
        if self.debug ==1:
            print("lat_maxPool3d_1_4_3x3:",out_4_lateral.size())

        out_4_lateral = self.lat_conv3d_1_4(out_4_lateral)
        if self.debug ==1:
            print("lat_conv3d_1_4:",out_4_lateral.size())

        # out_4_lateral = self.squeeze1_4(out_4_lateral)
        
        out = self.maxPool3d_5a_2x2(out) 
        if self.debug ==1:
            print("maxPool3d_5a_2x2:",out.size())

        out = self.mixed_5b(out)
        if self.debug ==1:
            print("mixed_5b:",out.size())

        out = self.mixed_5c(out)
        if self.debug ==1:
            print("mixed_5c:",out.size())

        out_1 = out

        out = self.l2_conv3d_1a_7x7(inp[:, :, ::2, :, :])

        if self.debug ==1:
            print("l2_conv3d_1a_7x7:",out.size())

        out2_1_lateral = self.lat_maxPool3d_2_1_3x3(out)
        if self.debug ==1:
            print("lat_maxPool3d_2_1_3x3:",out2_1_lateral.size())    

        out2_1_lateral = self.lat_conv3d_2_1(out2_1_lateral)
        if self.debug ==1:
            print("lat_conv3d_2_1:",out2_1_lateral.size())  
        # out2_1_lateral = self.squeeze2_1(out2_1_lateral)

        # print("out_1_lateral",out_1_lateral.size())
        # out = out*out_1_lateral
        out = torch.cat((out_1_lateral, out), 2)
        if self.debug ==1:
            print("torch.cat((out_1_lateral, out), 2):",out.size())  

        out = self.l2_maxPool3d_2a_3x3(out)
        if self.debug ==1:
            print("l2_maxPool3d_2a_3x3:",out.size())  
        out = self.l2_conv3d_2b_1x1(out)
        if self.debug ==1:
            print("l2_conv3d_2b_1x1:",out.size())  
        out = self.l2_conv3d_2c_3x3(out)
        if self.debug ==1:
            print("l2_conv3d_2c_3x3:",out.size())  

        out2_2_lateral = self.lat_maxPool3d_2_2_3x3(out)
        if self.debug ==1:
            print("lat_maxPool3d_2_2_3x3:",out2_2_lateral.size())  

        out2_2_lateral = self.lat_conv3d_2_2(out2_2_lateral)
        if self.debug ==1:
            print("out2_2_lateral:",out2_2_lateral.size()) 
        # out2_2_lateral =  self.squeeze2_2(out2_2_lateral)
        # out = out*out_2_lateral
        out = torch.cat((out_2_lateral, out), 2)
        if self.debug ==1:
            print("torch.cat((out_2_lateral, out), 2):",out.size()) 

        out = self.l2_maxPool3d_3a_3x3(out)
        if self.debug ==1:
            print("l2_maxPool3d_3a_3x3:",out.size()) 

        out = self.l2_mixed_3b(out)
        if self.debug ==1:
            print("l2_mixed_3b:",out.size()) 

        out = self.l2_mixed_3c(out)
        if self.debug ==1:
            print("l2_mixed_3c:",out.size()) 

        out2_3_lateral = self.lat_maxPool3d_2_3_3x3(out)
        if self.debug ==1:
            print("out2_3_lateral:",out2_3_lateral.size())

        out2_3_lateral = self.lat_conv3d_2_3(out2_3_lateral)
        if self.debug ==1:
            print("lat_conv3d_2_3:",out2_3_lateral.size())

        # out2_3_lateral  = self.squeeze2_3(out2_3_lateral)
        # out = out*out_3_lateral
        out = torch.cat((out_3_lateral, out), 2)
        if self.debug ==1:
            print("torch.cat((out_3_lateral, out), 2):",out.size())
        out = self.l2_maxPool3d_4a_3x3(out)      
        if self.debug ==1:
            print("l2_maxPool3d_4a_3x3:",out.size()) 
        out = self.l2_mixed_4b(out)
        if self.debug ==1:
            print("mixed_4b:",out.size())
        out = self.l2_mixed_4c(out)
        if self.debug ==1:
            print("mixed_4c:",out.size())
        out = self.l2_mixed_4d(out)
        if self.debug ==1:
            print("mixed_4d:",out.size())
        out = self.l2_mixed_4e(out)
        if self.debug ==1:
            print("mixed_4e:",out.size())
        out = self.l2_mixed_4f(out)
        if self.debug ==1:
            print("mixed_4f:",out.size())

        out2_4_lateral = self.lat_maxPool3d_2_4_3x3(out)
        if self.debug ==1:
            print("lat_maxPool3d_2_4_3x3:",out2_4_lateral.size())
        out2_4_lateral = self.lat_conv3d_2_4(out2_4_lateral)
        if self.debug ==1:
            print("lat_conv3d_2_4:",out2_4_lateral.size())
        # out2_4_lateral  = self.squeeze2_4(out2_4_lateral)
        # out = out*out_4_lateral
        out = torch.cat((out_4_lateral, out), 2)
        if self.debug ==1:
            print("torch.cat((out_4_lateral, out), 2):",out.size())
        out = self.l2_maxPool3d_5a_2x2(out)     
        if self.debug ==1:
            print("l2_maxPool3d_5a_2x2:",out.size())
        out = self.l2_mixed_5b(out)
        if self.debug ==1:
            print("mixed_5b:",out.size())
        out = self.l2_mixed_5c(out)
        if self.debug ==1:
            print("mixed_5c:",out.size())
        out_2 = out

        out = self.l4_conv3d_1a_7x7(inp[:, :, ::4, :, :])
        if self.debug ==1:
            print("conv3d_1a_7x7:",out.size())

        out4_1_lateral = self.lat_maxPool3d_4_1_3x3(out)
        if self.debug ==1:
            print("lat_maxPool3d_4_1_3x3:",out.size())
        out4_1_lateral = self.lat_conv3d_4_1(out4_1_lateral)
        if self.debug ==1:
            print("lat_conv3d_4_1:",out4_1_lateral.size())
        # out4_1_lateral = self.squeeze4_1(out4_1_lateral)
        # out = out*out2_1_lateral
        out = torch.cat((out2_1_lateral, out), 2)
        if self.debug ==1:
            print("torch.cat((out2_1_lateral, out), 2):",out.size())
        out = self.l4_maxPool3d_2a_3x3(out)
        if self.debug ==1:
            print("maxPool3d_2a_3x3:",out.size())
        out = self.l4_conv3d_2b_1x1(out)
        if self.debug ==1:
            print("conv3d_2b_1x1:",out.size())
        out = self.l4_conv3d_2c_3x3(out)
        if self.debug ==1:
            print("conv3d_2c_3x3:",out.size())

        out4_2_lateral = self.lat_maxPool3d_4_2_3x3(out)  
        if self.debug ==1:
            print("lat_maxPool3d_4_2_3x3:",out4_2_lateral.size())
        out4_2_lateral = self.lat_conv3d_4_2(out4_2_lateral)
        if self.debug ==1:
            print("lat_conv3d_4_2:",out4_2_lateral.size())
        # out4_2_lateral = self.squeeze4_2(out4_2_lateral)
        # out = out*out2_2_lateral
        out = torch.cat((out2_2_lateral, out), 2)
        if self.debug ==1:
            print("torch.cat((out2_2_lateral, out), 2):",out.size())
        
        out = self.l4_maxPool3d_3a_3x3(out)
        if self.debug ==1:
            print("maxPool3d_3a_3x3:",out.size())
        out = self.l4_mixed_3b(out)
        if self.debug ==1:
            print("mixed_3b:",out.size())
        out = self.l4_mixed_3c(out)
        if self.debug ==1:
            print("mixed_3c:",out.size())

        out4_3_lateral = self.lat_maxPool3d_4_3_3x3(out)
        if self.debug ==1:
            print("lat_maxPool3d_4_3_3x3:",out4_3_lateral.size())
        out4_3_lateral = self.lat_conv3d_4_3(out4_3_lateral)
        if self.debug ==1:
            print("lat_conv3d_4_3:",out4_3_lateral.size())
        # out4_3_lateral = self.squeeze4_3(out4_3_lateral)
        # out = out*out2_3_lateral
        out = torch.cat((out2_3_lateral, out), 2)
        if self.debug ==1:
            print("torch.cat((out2_3_lateral, out), 2):",out4_3_lateral.size())

        out = self.l4_maxPool3d_4a_3x3(out)      
        if self.debug ==1:
            print("maxPool3d_4a_3x3_16:",out.size())      
        out = self.l4_mixed_4b(out)
        if self.debug ==1:
            print("mixed_4b:",out.size())
        out = self.l4_mixed_4c(out)
        if self.debug ==1:
            print("mixed_4c:",out.size())
        out = self.l4_mixed_4d(out)
        if self.debug ==1:
            print("mixed_4d:",out.size())
        out = self.l4_mixed_4e(out)
        if self.debug ==1:
            print("mixed_4e:",out.size())
        out = self.l4_mixed_4f(out)
        if self.debug ==1:
            print("mixed_4f:",out.size())

        out4_4_lateral = self.lat_maxPool3d_4_4_3x3(out)
        if self.debug ==1:
            print("lat_maxPool3d_4_4_3x3:",out4_4_lateral.size())
        out4_4_lateral = self.lat_conv3d_4_4(out4_4_lateral)
        if self.debug ==1:
            print("lat_conv3d_4_4:",out4_4_lateral.size())
        # out4_4_lateral = self.squeeze4_4(out4_4_lateral)
        # out = out*out2_4_lateral
        out = torch.cat((out2_4_lateral, out), 2)
        if self.debug ==1:
            print("out2_4_lateral:",out.size())

        out = self.l4_maxPool3d_5a_2x2(out)     
        if self.debug ==1:
            print("l4_maxPool3d_5a_2x2:",out.size())
        out = self.l4_mixed_5b(out)
        if self.debug ==1:
            print("mixed_5b:",out.size())
        out = self.l4_mixed_5c(out)
        if self.debug ==1:
            print("mixed_5c:",out.size())
        out_4 = out

        out = self.l8_conv3d_1a_7x7(inp[:, :, ::8, :, :])
        if self.debug ==1:
            print("l8_conv3d_1a_7x7:",out.size())
        # out8_1_lateral = out
        # out = out*out4_1_lateral
        out = torch.cat((out4_1_lateral, out), 2)
        if self.debug ==1:
            print("conv3d_1a_7x7:",out.size())
        out = self.l8_maxPool3d_2a_3x3(out)
        if self.debug ==1:
            print("maxPool3d_2a_3x3:",out.size())
        out = self.l8_conv3d_2b_1x1(out)
        if self.debug ==1:
            print("conv3d_2b_1x1:",out.size())
        out = self.l8_conv3d_2c_3x3(out)
        if self.debug ==1:
            print("conv3d_2c_3x3:",out.size())

        # out8_2_lateral = out
        out = out*out4_2_lateral
        out = torch.cat((out4_2_lateral, out), 2)
        if self.debug ==1:
            print("torch.cat((out4_2_lateral, out), 2):",out.size())
        out = self.l8_maxPool3d_3a_3x3(out)
        if self.debug ==1:
            print("maxPool3d_3a_3x3:",out.size())
        out = self.l8_mixed_3b(out)
        if self.debug ==1:
            print("mixed_3b:",out.size())
        out = self.l8_mixed_3c(out)
        if self.debug ==1:
            print("mixed_3c:",out.size())
           
        # print("maxPool3d_4a_3x3_16:",out.size())  

        # out8_3_lateral = out   
        # out = out*out4_3_lateral
        out = torch.cat((out4_3_lateral, out), 2)
        if self.debug ==1:
            print("torch.cat((out4_3_lateral, out), 2):",out.size())
        out = self.l8_maxPool3d_4a_3x3(out)   
        if self.debug ==1:
            print("l8_maxPool3d_4a_3x3:",out.size())
        out = self.l8_mixed_4b(out)
        if self.debug ==1:
            print("mixed_4b:",out.size())
        out = self.l8_mixed_4c(out)
        if self.debug ==1:
            print("mixed_4c:",out.size())
        out = self.l8_mixed_4d(out)
        if self.debug ==1:
            print("mixed_4d:",out.size())
        out = self.l8_mixed_4e(out)
        if self.debug ==1:
            print("mixed_4e:",out.size())
        out = self.l8_mixed_4f(out)
        if self.debug ==1:
            print("mixed_4f:",out.size())
        

        # out8_4_lateral = out  
        # out = out*out4_4_lateral
        out = torch.cat((out4_4_lateral, out), 2)
        if self.debug ==1:
            print("torch.cat((out4_4_lateral, out), 2):",out.size())
        out = self.l8_maxPool3d_5a_2x2(out)   
        if self.debug ==1:
            print("l8_maxPool3d_5a_2x2:",out.size())
        out = self.l8_mixed_5b(out)
        if self.debug ==1:
            print("mixed_5b:",out.size())
        out = self.l8_mixed_5c(out)
        if self.debug ==1:
            print("mixed_5c:",out.size())
        out_8 = out
        if self.debug ==1:
            print("out_1:",out_1.size())
            print("out_2:",out_2.size())
            print("out_4:",out_4.size())
            print("out:",out.size())      
        
        out = torch.cat((out_1,out_2, out_4, out), 2)
        if self.debug ==1:  
            print("out_cat:",out.size())


        out_8 = self.avg_pool(out_8)
        if self.debug ==1:
            print("avg_pool:",out_8.size())
        out_8 = self.dropout(out_8)
        if self.debug ==1:
            print("dropout:",out_8.size())
        out_8 = self.conv3d_0c_1x1_t(out_8)
        if self.debug ==1:
            print("conv3d_0c_1x1_t:",out_8.size())
        out_8 = out_8.squeeze(3)
        if self.debug ==1:
            print("squeeze:",out_8.size())
        out_8 = out_8.squeeze(3)
        if self.debug ==1:
            print("squeeze:",out_8.size())
        out_8 = out_8.mean(2)
        if self.debug ==1:
            print("mean:",out_8.size())
        out_8 = self.softmax(out_8)
        if self.debug ==1:
            print("softmax:",out_8.size())

        out_4 = self.avg_pool(out_4)
        if self.debug ==1:
            print("avg_pool:",out_4.size())
        out_4 = self.dropout(out_4)
        if self.debug ==1:
            print("dropout:",out_4.size())
        out_4 = self.conv3d_0c_1x1_t(out_4)
        if self.debug ==1:
            print("conv3d_0c_1x1_t:",out_4.size())
        out_4 = out_4.squeeze(3)
        if self.debug ==1:
            print("squeeze:",out_4.size())
        out_4 = out_4.squeeze(3)
        if self.debug ==1:
            print("squeeze:",out_4.size())
        out_4 = out_4.mean(2)
        if self.debug ==1:
            print("mean:",out_4.size())
        out_4 = self.softmax(out_4)
        if self.debug ==1:
            print("out_4:",out_4.size())

        out_2 = self.avg_pool(out_2)
        if self.debug ==1:
            print("avg_pool:",out_2.size())
        out_2 = self.dropout(out_2)
        if self.debug ==1:
            print("dropout:",out_2.size())
        out_2 = self.conv3d_0c_1x1_t(out_2)
        if self.debug ==1:
            print("conv3d_0c_1x1_t:",out_2.size())
        out_2 = out_2.squeeze(3)
        if self.debug ==1:
            print("squeeze:",out_2.size())
        out_2 = out_2.squeeze(3)
        if self.debug ==1:
            print("squeeze:",out_2.size())
        out_2 = out_2.mean(2)
        if self.debug ==1:
            print("mean:",out_2.size())
        out_2 = self.softmax(out_2)
        if self.debug ==1:
            print("out_2:",out_2.size())

        out_1 = self.avg_pool(out_1)
        if self.debug ==1:
            print("avg_pool:",out_1.size())
        out_1 = self.dropout(out_1)
        if self.debug ==1:
            print("dropout:",out_1.size())
        out_1 = self.conv3d_0c_1x1_t(out_1)
        if self.debug ==1:
            print("conv3d_0c_1x1_t:",out_1.size())
        out_1 = out_1.squeeze(3)
        if self.debug ==1:
            print("squeeze:",out_1.size())
        out_1 = out_1.squeeze(3)
        if self.debug ==1:
            print("squeeze:",out_1.size())
        out_1 = out_1.mean(2)
        if self.debug ==1:
            print("mean:",out_1.size())
        out_1 = self.softmax(out_1)
        if self.debug ==1:
            print("out_1:",out_1.size())


        out = self.avg_pool(out)
        if self.debug ==1:
            print("avg_pool:",out.size())
        out = self.dropout(out)
        if self.debug ==1:
            print("dropout:",out.size())
        out = self.conv3d_0c_1x1_t(out)
        if self.debug ==1:
            print("conv3d_0c_1x1_t:",out.size())
        out = out.squeeze(3)
        if self.debug ==1:
            print("squeeze:",out.size())
        out = out.squeeze(3)
        if self.debug ==1:
            print("squeeze:",out.size())
        out = out.mean(2)
        if self.debug ==1:
            print("mean:",out.size())
        out = self.softmax(out)
        if self.debug ==1:
            print("out:",out.size())
        del out_1_lateral,out_2_lateral,out_3_lateral,out_4_lateral,
        out2_1_lateral,out2_2_lateral,out2_3_lateral,out2_4_lateral,
        out4_1_lateral,out4_2_lateral,out4_3_lateral,out4_4_lateral

        return out, out_1,out_2,out_4,out_8#out_logits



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

