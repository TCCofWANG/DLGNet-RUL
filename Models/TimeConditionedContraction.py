import torch
import torch.nn as nn
import torch.nn.functional as F



class TCC_Encoder(nn.Module):

    def __init__(self, d_model, time_dim=16, depth=3):
        super().__init__()

        self.time_embed = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_model + time_dim),
                nn.Linear(d_model + time_dim, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model)
            )
            for _ in range(depth)
        ])

    def forward(self, z, t):

        B, T, D = z.shape

        t_emb = self.time_embed(t.view(B,1))\
                    .unsqueeze(1)\
                    .expand(-1,T,-1)

        h = z

        for layer in self.layers:
            h_cat = torch.cat([h, t_emb], dim=-1)
            flow = torch.tanh(layer(h_cat))
            h = h + flow   # contraction-style update

        return h

class Predictor(nn.Module):
    def __init__(self, args):
        super(Predictor, self).__init__()
        self.hidden_dim = args.hidden_dim
        self.feature_num = args.num_nodes
        self.dropout = args.dropout

        self.fc = nn.Sequential(nn.Linear(self.hidden_dim, self.hidden_dim), nn.Sigmoid())


        self.channel_fc = nn.Sequential ( nn.Linear ( self.hidden_dim , self.hidden_dim ) , nn.ELU ( ) ,
                                       nn.Linear ( self.hidden_dim , 1 ) )
        self.final_fc =  nn.Sequential ( nn.Linear ( self.feature_num , self.feature_num ) , nn.ELU ( ) ,
                                       nn.Linear ( self.feature_num , 1 ) )
    def forward(self, h_refined):
        fc_output = self.channel_fc( h_refined ).permute( 0, 2, 1 ) # channel_fc: H->1, (B,C,1)->(B,1,C)
        fc_output = self.final_fc( fc_output ).permute( 0, 2, 1 ) # final_fc: C->1, (B,1,1)->(B,1,1)

        rul_prediction = F.softplus(fc_output.squeeze(1)) # (B, (1)RUL)
        return rul_prediction


class TimeConditionedContraction_RUL(nn.Module):
    def __init__(self, args):
        super(TimeConditionedContraction_RUL, self).__init__()
        self.lift = nn.Sequential(
        nn.Linear(args.input_length, args.hidden_dim),
        nn.GELU(),
        nn.Linear(args.hidden_dim, args.hidden_dim)
        )
        self.tccm =TCC_Encoder(args.hidden_dim)
        self.predictor = Predictor(args)

    def forward(self, x_in , OCC=None) :
        h = self.lift(x_in.permute ( 0 , 2 , 1 ))

        # normalized cycle position
        t = OCC

        h_refined, aux = self.tccm(h,t)

        rul = self.predictor(h_refined)
        return rul