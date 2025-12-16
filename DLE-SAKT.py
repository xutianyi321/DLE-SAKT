from BaseModel import BaseModel
import torch.nn as nn
import torch
import numpy as np
import torch.nn.functional as F
from copy import deepcopy
import random
import tqdm
from utils import *
from metric import *
from collections import defaultdict
from utils import get_performance


def positive_activate(mode, input_tensor):
    if mode == 'sigmoid':
        return torch.sigmoid(input_tensor)
    if mode == 'softplus':
        return F.softplus(input_tensor)
    if mode == 'relu':
        return torch.relu(input_tensor)
    if mode == 'softmax':
        return input_tensor.softmax(0)
    if mode == 'none':
        return input_tensor
    return input_tensor


class Positive_Linear(nn.Module):
    def __init__(self, d_in, d_out, mode):
        super(Positive_Linear, self).__init__()
        self.weight = nn.Parameter(torch.randn(d_in, d_out))
        self.mode = mode

    def forward(self, input_tensor):
        return input_tensor.matmul(positive_activate(self.mode, self.weight))


class GraphStateKT(BaseModel):

    @staticmethod
    def parse_args(parser):
        super(GraphStateKT, GraphStateKT).parse_args(parser)
        parser.add_argument('--d_hidden', type=int, default=128,
                            help='Dimension of embedding and hidden states.')
        parser.add_argument('--k_hidden', type=int, default=16,
                            help='Dimension of hidden knowledge mastery.')
        parser.add_argument('--pos_mode', type=str, default='sigmoid',
                            help='Positive projection mode.')
        parser.add_argument('--k_hop', type=int, default=1,
                            help='Hops of graph operation.')
        parser.add_argument('--thresh', type=float, default=0.5,
                            help='Threshold of relevance.')
        parser.add_argument('--tau', type=float, default=0.2,
                            help='Temperature.')
        parser.add_argument('--alpha', type=float, default=0.01,
                            help='Time interval factor.')
        parser.add_argument('--top_k_peers', type=int, default=20)
        parser.add_argument('--epsilon', type=float, default=0.1)

        parser.add_argument('--no_graph', action='store_true',
                            help='Disable all graph propagation (identity adj).')
        parser.add_argument('--no_rel', action='store_true',
                            help='Disable prerequisite-REL edges only.')
        parser.add_argument('--no_pre', action='store_true',
                            help='Disable PRE edges only.')
        parser.add_argument('--no_sub', action='store_true',
                            help='Disable SUB edges only.')

        parser.add_argument('--no_alpha', action='store_true',
                            help='Disable item-knowledge relevance alpha (set to 1).')
        parser.add_argument('--no_time', action='store_true',
                            help='Disable learn/forget time kernels (set to 0).')
        parser.add_argument('--no_diff', action='store_true',
                            help='Disable difficulty head (diff=0).')

        parser.add_argument('--no_gain_prop', action='store_true',
                            help='No graph propagation for GAIN branch.')
        parser.add_argument('--no_loss_prop', action='store_true',
                            help='No graph propagation for LOSS branch.')

        # alternative neighbor / time / importance configs
        parser.add_argument('--neighbor_mode', type=str, default='topk',
                            choices=['topk', 'softmax', 'epsilon', 'learnable_k'],
                            help='Neighbor selection strategy')
        parser.add_argument('--time_decay', type=str, default='exp',
                            choices=['exp', 'super_exp', 'piecewise'],
                            help='Time decay function')
        parser.add_argument('--importance', type=str, default='learnable',
                            choices=['learnable', 'degree', 'betweenness'],
                            help='Node importance measure')
        parser.add_argument('--update_mode', type=str, default='sync',
                            choices=['sync', 'async'],
                            help='Graph update mode')
        parser.add_argument('--edge_mode', type=str, default='joint',
                            choices=['joint', 'freeze'],
                            help='Edge training mode')

        # causal / ablation switches
        parser.add_argument('--shuffle_time', action='store_true',
                            help='Shuffle timestamps')
        parser.add_argument('--shuffle_graph', action='store_true',
                            help='Shuffle edges')
        parser.add_argument('--random_graph', action='store_true',
                            help='Use random graph')
        parser.add_argument('--no_question_feat', action='store_true',
                            help='Remove question features')
        parser.add_argument('--no_skill_feat', action='store_true',
                            help='Remove skill features')

        parser.add_argument('--viz_students', type=str, default='',
                            help='Comma-separated batch-local student indices to log (e.g. "0,2,5"). If empty, defaults to first min(5,B) per batch.')
        parser.add_argument('--case_log', action='store_true',
                            help='Enable per-batch case-study logging (default: disabled).')

    def __init__(self, args):
        super().__init__(args)

        viz_students_str = getattr(args, 'viz_students', '') or ''
        if viz_students_str.strip() == '':
            self.viz_students = None
        else:
            try:
                self.viz_students = [int(x) for x in viz_students_str.split(',')
                                     if x.strip() != '']
            except Exception:
                self.viz_students = None

        self.case_log = bool(getattr(args, 'case_log', False))
        self.pos_mode = args.pos_mode

        self.init_hidden = nn.Parameter(
            torch.randn(self.args.n_knows + 1, self.args.k_hidden)
        )
        self.know_master_proj = Positive_Linear(self.args.k_hidden, 1, 'softmax')
        self.know_embedding = nn.Embedding(
            args.n_knows + 1, args.d_hidden, padding_idx=0
        )
        self.prob_embedding = nn.Embedding(
            args.n_probs + 1, args.d_hidden, padding_idx=0
        )

        self.req_matrix = nn.Linear(self.args.d_hidden, self.args.d_hidden, bias=False)
        self.rel_matrix = nn.Linear(self.args.d_hidden, self.args.d_hidden, bias=False)

        self.agg_rel_matrix = nn.ModuleList([
            Positive_Linear(self.args.k_hidden, self.args.k_hidden, 'softmax')
            for _ in range(self.args.k_hop)
        ])
        self.agg_pre_matrix = nn.ModuleList([
            Positive_Linear(self.args.k_hidden, self.args.k_hidden, 'softmax')
            for _ in range(self.args.k_hop)
        ])
        self.agg_sub_matrix = nn.ModuleList([
            Positive_Linear(self.args.k_hidden, self.args.k_hidden, 'softmax')
            for _ in range(self.args.k_hop)
        ])

        self.prob_diff_mlp = nn.Sequential(
            nn.Linear(2 * self.args.d_hidden, self.args.d_hidden),
            nn.ReLU(),
            nn.Linear(self.args.d_hidden, 1)
        )

        self.gain_ffn = nn.Sequential(
            nn.Linear(2 * self.args.d_hidden + self.args.k_hidden, self.args.d_hidden),
            nn.ReLU(),
            nn.Linear(self.args.d_hidden, self.args.k_hidden),
        )

        self.gain_matrix_rel = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.gain_matrix_pre = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.gain_matrix_sub = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.gain_output_rel = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.gain_output_pre = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.gain_output_sub = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )

        self.loss_ffn = nn.Sequential(
            nn.Linear(2 * self.args.d_hidden + self.args.k_hidden, self.args.d_hidden),
            nn.ReLU(),
            nn.Linear(self.args.d_hidden, self.args.k_hidden),
        )

        self.loss_matrix_rel = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.loss_matrix_pre = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.loss_matrix_sub = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.loss_output_rel = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.loss_output_pre = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.loss_output_sub = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )

        rel_map = args.rel_map
        rel_map = (rel_map > args.thresh).astype(np.float32)
        self.rel_map = torch.BoolTensor(rel_map).to(args.device)
        pre_map = args.pre_map
        pre_map = (pre_map > args.thresh).astype(np.float32)
        self.pre_map = torch.BoolTensor(pre_map).to(args.device)
        if args.thresh == 0:
            self.rel_map = torch.ones_like(self.rel_map)
            self.pre_map = torch.ones_like(self.pre_map)
        self.sub_map = self.pre_map.transpose(-1, -2)

        if getattr(self.args, 'shuffle_graph', False):
            # permute node indices while keeping original topology structure
            NK = self.rel_map.size(0)
            perm = torch.randperm(NK, device=self.rel_map.device)
            self.rel_map = self.rel_map[perm][:, perm]
            self.pre_map = self.pre_map[perm][:, perm]
            self.sub_map = self.pre_map.transpose(-1, -2)
        elif getattr(self.args, 'random_graph', False):
            # random graph with approximately same edge density
            def _rand_like(mask_bool: torch.Tensor) -> torch.Tensor:
                p = mask_bool.float().mean()
                return (torch.rand_like(mask_bool.float()) < p).bool()

            self.rel_map = _rand_like(self.rel_map)
            self.pre_map = _rand_like(self.pre_map)
            self.sub_map = self.pre_map.transpose(-1, -2)

        self.decision_mlp = nn.Sequential(
            nn.Linear(4 * self.args.d_hidden + self.args.k_hidden,
                      2 * self.args.d_hidden),
            nn.ReLU(),
            nn.Linear(2 * self.args.d_hidden, 2),
        )

        self.learn_mlp = nn.Sequential(
            nn.Linear(4 * self.args.d_hidden + self.args.k_hidden,
                      2 * self.args.d_hidden),
            nn.ReLU(),
            nn.Linear(2 * self.args.d_hidden, self.args.k_hidden),
        )

        self.learn_matrix_rel = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.learn_matrix_pre = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.learn_matrix_sub = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.learn_output_rel = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.learn_output_pre = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.learn_output_sub = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )

        self.learn_kernel_matrix_rel = nn.ModuleList(
            [nn.Linear(self.args.d_hidden, self.args.k_hidden, bias=False)] +
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop - 1)]
        )
        self.learn_kernel_matrix_pre = nn.ModuleList(
            [nn.Linear(self.args.d_hidden, self.args.k_hidden, bias=False)] +
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop - 1)]
        )
        self.learn_kernel_matrix_sub = nn.ModuleList(
            [nn.Linear(self.args.d_hidden, self.args.k_hidden, bias=False)] +
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop - 1)]
        )
        self.learn_kernel_output_rel = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.learn_kernel_output_pre = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.learn_kernel_output_sub = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )

        self.forget_kernel_matrix_rel = nn.ModuleList(
            [nn.Linear(self.args.d_hidden, self.args.k_hidden, bias=False)] +
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop - 1)]
        )
        self.forget_kernel_matrix_pre = nn.ModuleList(
            [nn.Linear(self.args.d_hidden, self.args.k_hidden, bias=False)] +
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop - 1)]
        )
        self.forget_kernel_matrix_sub = nn.ModuleList(
            [nn.Linear(self.args.d_hidden, self.args.k_hidden, bias=False)] +
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop - 1)]
        )
        self.forget_kernel_output_rel = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.forget_kernel_output_pre = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )
        self.forget_kernel_output_sub = nn.ModuleList(
            [nn.Linear(self.args.k_hidden, self.args.k_hidden, bias=False)
             for _ in range(self.args.k_hop)]
        )

    def forward(self, feed_dict):
        knows = feed_dict['knows']   # [B, S, K]
        corrs = feed_dict['corrs']   # [B, S]
        probs = feed_dict['probs']   # [B, S]
        times = feed_dict['times']   # [B, S]

        B, S, K = knows.size()
        DH, KH, NK = self.args.d_hidden, self.args.k_hidden, self.args.n_knows + 1

        h = self.init_hidden.repeat(B, 1, 1)  # [B, NK, KH]
        h_initial = h

        do_log = getattr(self, 'case_log', False)
        if do_log:
            feed_dict.setdefault('logs', {})
            logs = feed_dict['logs']
            logs.setdefault('case_studies', [])
            logs['_case_tmp'] = []
        else:
            logs = None

        feed_dict['h'] = h
        feed_dict['h_initial'] = h_initial

        total_know_embedding = self.know_embedding.weight        # [NK, DH]
        prob_embedding = self.prob_embedding(probs)              # [B, S, DH]
        know_embedding = self.know_embedding(knows)              # [B, S, K, DH]

        if self.args.no_question_feat:
            prob_embedding = torch.zeros_like(prob_embedding)
        if self.args.no_skill_feat:
            know_embedding = torch.zeros_like(know_embedding)

        alpha_matrix = self.req_matrix(prob_embedding).matmul(
            total_know_embedding.transpose(-1, -2)
        ).sigmoid()                                              # [B, S, NK]

        beta_matrix = self.req_matrix(total_know_embedding).matmul(
            total_know_embedding.transpose(-1, -2)
        ).sigmoid()                                              # [NK, NK]

        rel_map = self.rel_map
        pre_map = self.pre_map
        sub_map = self.sub_map
        rel_map_f = rel_map.float()
        pre_map_f = pre_map.float()
        sub_map_f = sub_map.float()

        beta_rel_tilde = beta_matrix * rel_map_f / \
            rel_map_f.sum(-1, True).clamp(min=1.0)
        beta_pre_tilde = beta_matrix * pre_map_f / \
            pre_map_f.sum(-1, True).clamp(min=1.0)
        beta_sub_tilde = beta_matrix * sub_map_f / \
            sub_map_f.sum(-1, True).clamp(min=1.0)

        I = torch.eye(NK, device=beta_matrix.device)

        if getattr(self.args, 'no_graph', False):
            beta_rel_tilde = I
            beta_pre_tilde = I
            beta_sub_tilde = I
        else:
            if getattr(self.args, 'no_rel', False):
                beta_rel_tilde = I
            if getattr(self.args, 'no_pre', False):
                beta_pre_tilde = I
            if getattr(self.args, 'no_sub', False):
                beta_sub_tilde = I

        scores = []

        # learn kernel
        lk_tilde = total_know_embedding
        for k in range(self.args.k_hop):
            lk_tilde_1_rel = self.learn_kernel_matrix_rel[k](lk_tilde)
            lk_tilde_2_rel = self.aggregate_neighbors(
                beta_rel_tilde, lk_tilde_1_rel, mode=self.args.neighbor_mode
            )
            lk_tilde_3_rel = lk_tilde_2_rel
            lk_tilde_4_rel = self.learn_kernel_output_rel[k](
                lk_tilde_3_rel.relu()
            )

            lk_tilde_1_pre = self.learn_kernel_matrix_pre[k](lk_tilde)
            lk_tilde_2_pre = self.aggregate_neighbors(
                beta_pre_tilde, lk_tilde_1_pre, mode=self.args.neighbor_mode
            )
            lk_tilde_3_pre = lk_tilde_2_pre
            lk_tilde_4_pre = self.learn_kernel_output_pre[k](
                lk_tilde_3_pre.relu()
            )

            lk_tilde_1_sub = self.learn_kernel_matrix_sub[k](lk_tilde)
            lk_tilde_2_sub = self.aggregate_neighbors(
                beta_sub_tilde, lk_tilde_1_sub, mode=self.args.neighbor_mode
            )
            lk_tilde_3_sub = lk_tilde_2_sub
            lk_tilde_4_sub = self.learn_kernel_output_sub[k](
                lk_tilde_3_sub.relu()
            )

            if k == 0:
                lk_tilde = lk_tilde_4_rel
            else:
                lk_tilde = lk_tilde + lk_tilde_4_rel

            lk_tilde = lk_tilde + lk_tilde_4_pre
            lk_tilde = lk_tilde + lk_tilde_4_sub

        learn_kernel_para = F.softplus(lk_tilde) * self.args.alpha  # [NK, KH]

        # forget kernel
        fk_tilde = total_know_embedding
        for k in range(self.args.k_hop):
            fk_tilde_1_rel = self.forget_kernel_matrix_rel[k](fk_tilde)
            fk_tilde_2_rel = self.aggregate_neighbors(
                beta_rel_tilde, fk_tilde_1_rel, mode=self.args.neighbor_mode
            )
            fk_tilde_3_rel = fk_tilde_2_rel
            fk_tilde_4_rel = self.forget_kernel_output_rel[k](
                fk_tilde_3_rel.relu()
            )

            fk_tilde_1_pre = self.forget_kernel_matrix_pre[k](fk_tilde)
            fk_tilde_2_pre = self.aggregate_neighbors(
                beta_pre_tilde, fk_tilde_1_pre, mode=self.args.neighbor_mode
            )
            fk_tilde_3_pre = fk_tilde_2_pre
            fk_tilde_4_pre = self.forget_kernel_output_pre[k](
                fk_tilde_3_pre.relu()
            )

            fk_tilde_1_sub = self.forget_kernel_matrix_sub[k](fk_tilde)
            fk_tilde_2_sub = self.aggregate_neighbors(
                beta_sub_tilde, fk_tilde_1_sub, mode=self.args.neighbor_mode
            )
            fk_tilde_3_sub = fk_tilde_2_sub
            fk_tilde_4_sub = self.forget_kernel_output_sub[k](
                fk_tilde_3_sub.relu()
            )

            if k == 0:
                fk_tilde = fk_tilde_4_rel
            else:
                fk_tilde = fk_tilde + fk_tilde_4_rel

            fk_tilde = fk_tilde + fk_tilde_4_pre
            fk_tilde = fk_tilde + fk_tilde_4_sub

        forget_kernel_para = F.softplus(fk_tilde) * self.args.alpha  # [NK, KH]

        feed_dict['lambda_learn'] = learn_kernel_para
        feed_dict['lambda_forget'] = forget_kernel_para

        learn_count = torch.zeros(B, NK).to(h.device).long()
        feed_dict['learn_count'] = learn_count

        for i in range(S):
            h = h.clamp(min=-10, max=10)

            prob = probs[:, i]
            time = times[:, i]

            if i > 0:
                prev_time = times[:, i - 1]
                delta_t = (time - prev_time).clamp(min=0).float()
                if self.args.time_decay == 'exp':
                    decay = torch.exp(-0.1 * delta_t)
                elif self.args.time_decay == 'super_exp':
                    decay = torch.exp(-0.01 * (delta_t ** 2))
                elif self.args.time_decay == 'piecewise':
                    decay = torch.where(
                        delta_t < 5,
                        torch.ones_like(delta_t),
                        torch.exp(-0.05 * (delta_t - 5))
                    )
                else:
                    decay = torch.ones_like(delta_t)
                feed_dict['delta_t'] = decay[:, None, None]
            else:
                feed_dict['delta_t'] = torch.ones(B, 1, 1, device=h.device)

            know = knows[:, i]   # [B, K]
            corr = corrs[:, i]   # [B]

            alpha = alpha_matrix[:, i]          # [B, NK]
            alpha_1 = alpha.unsqueeze(-1)       # [B, NK, 1]

            if getattr(self.args, 'no_alpha', False):
                alpha_1 = torch.ones_like(alpha_1)

            prob_emb = prob_embedding[:, i]         # [B, DH]
            know_emb = know_embedding[:, i].sum(-2) # [B, DH]
            know_emb = know_emb / (know > 0).sum(-1, True).clamp(1)
            know_prob_emb = torch.cat([know_emb, prob_emb], -1)  # [B, 2*DH]

            # propagate mastery
            h_tilde = h
            for k in range(self.args.k_hop):
                h_tilde_1_rel = self.agg_rel_matrix[k](h_tilde)
                h_tilde_1_pre = self.agg_pre_matrix[k](h_tilde)
                h_tilde_1_sub = self.agg_sub_matrix[k](h_tilde)

                h_tilde_2_rel = h_tilde_1_rel * alpha_1
                h_tilde_2_pre = h_tilde_1_pre * alpha_1
                h_tilde_2_sub = h_tilde_1_sub * alpha_1

                h_tilde_3_rel = self.aggregate_neighbors(
                    beta_rel_tilde, h_tilde_2_rel, mode=self.args.neighbor_mode
                )
                h_tilde_3_pre = self.aggregate_neighbors(
                    beta_pre_tilde, h_tilde_2_pre, mode=self.args.neighbor_mode
                )
                h_tilde_3_sub = self.aggregate_neighbors(
                    beta_sub_tilde, h_tilde_2_sub, mode=self.args.neighbor_mode
                )

                h_tilde = h_tilde + h_tilde_3_rel
                h_tilde = h_tilde + h_tilde_3_pre
                h_tilde = h_tilde + h_tilde_3_sub

            master = self.know_master_proj(h_tilde).squeeze(-1)  # [B, NK]
            master = master.gather(-1, know)                     # [B, K]
            master = master.masked_fill(know == 0, 0)
            master = master.sum(-1)
            master = master / (know > 0).sum(-1).clamp(1)

            diff = self.prob_diff_mlp(know_prob_emb).squeeze(-1)
            if getattr(self.args, 'no_diff', False):
                diff = torch.zeros_like(diff)

            score = (master - diff).sigmoid()
            scores.append(score)

            # case-study logging (pre-update)
            if hasattr(self, 'viz_students') and self.viz_students is not None:
                sel_idxs = [idx for idx in self.viz_students if 0 <= idx < B]
                if len(sel_idxs) == 0:
                    sel_idxs = list(range(min(5, B)))
            else:
                sel_idxs = list(range(min(5, B)))

            try:
                master_all_np = self.know_master_proj(h_tilde).squeeze(-1).detach().cpu().numpy()
            except Exception:
                master_all_np = None

            beta_combined = (beta_rel_tilde + beta_pre_tilde + beta_sub_tilde).detach().cpu().numpy()
            know_np = know.detach().cpu().numpy()
            score_np = score.detach().cpu().numpy()
            corr_np = corr.detach().cpu().numpy()
            try:
                decay_arr = feed_dict['delta_t'].detach().cpu().numpy().reshape(B)
            except Exception:
                decay_arr = np.ones(B)

            for b_local in sel_idxs:
                nonzero = np.where(know_np[b_local] > 0)[0]
                if nonzero.size == 0:
                    continue
                t_idx = int(nonzero[0])
                m_before = float(master_all_np[b_local, t_idx]) if master_all_np is not None else None

                topk_idxs, topk_vals = [], []
                if master_all_np is not None:
                    contribs = beta_combined[t_idx] * master_all_np[b_local]
                    topk_idx = np.argsort(-contribs)[:self.args.top_k_peers].tolist()
                    topk_val = contribs[topk_idx].tolist()
                    topk_idxs, topk_vals = topk_idx, topk_val

                if do_log:
                    logs.setdefault('_case_tmp', []).append({
                        'step': i,
                        'sample': int(b_local),
                        't_idx': t_idx,
                        'master_before': m_before,
                        'score': float(score_np[b_local]),
                        'label': int(corr_np[b_local]),
                        'delta_t': float(decay_arr[b_local]) if decay_arr is not None else None,
                        'topk_idxs': topk_idxs,
                        'topk_vals': topk_vals,
                        'master_after': None,
                        'master_delta': None,
                        'action_onehot': None,
                        'action_idx': None,
                        'reward': None,
                        'learn_count_before': learn_count.detach().cpu().numpy()[b_local].tolist()
                        if 'learn_count' in locals() else None,
                        'learn_count_after': None
                    })

            # gain & loss
            know_index = know[:, :, None].expand(B, K, KH)
            target_h = h.gather(-2, know_index)
            know_prob_emb_1 = know_prob_emb.unsqueeze(-2).expand(B, K, 2 * DH)

            gain = self.gain_ffn(torch.cat([know_prob_emb_1, target_h], -1))
            gain_1 = torch.zeros_like(h)
            total_gain = gain_1.scatter(-2, know_index, gain)

            for k in range(self.args.k_hop):
                total_gain_1_rel = self.gain_matrix_rel[k](total_gain)
                total_gain_2_rel = self.aggregate_neighbors(
                    beta_rel_tilde, total_gain_1_rel, mode=self.args.neighbor_mode
                )
                total_gain_3_rel = total_gain_2_rel * alpha_1
                total_gain_4_rel = self.gain_output_rel[k](total_gain_3_rel.relu())

                total_gain_1_pre = self.gain_matrix_pre[k](total_gain)
                total_gain_2_pre = self.aggregate_neighbors(
                    beta_pre_tilde, total_gain_1_pre, mode=self.args.neighbor_mode
                )
                total_gain_3_pre = total_gain_2_pre * alpha_1
                total_gain_4_pre = self.gain_output_pre[k](total_gain_3_pre.relu())

                total_gain_1_sub = self.gain_matrix_sub[k](total_gain)
                total_gain_2_sub = self.aggregate_neighbors(
                    beta_sub_tilde, total_gain_1_sub, mode=self.args.neighbor_mode
                )
                total_gain_3_sub = total_gain_2_sub * alpha_1
                total_gain_4_sub = self.gain_output_sub[k](total_gain_3_sub.relu())

                total_gain = total_gain + total_gain_4_rel
                total_gain = total_gain + total_gain_4_pre
                total_gain = total_gain + total_gain_4_sub

            total_gain = total_gain.relu()

            loss = self.loss_ffn(torch.cat([know_prob_emb_1, target_h], -1))
            loss_1 = torch.zeros_like(h)
            total_loss = loss_1.scatter(-2, know_index, loss)

            for k in range(self.args.k_hop):
                total_loss_1_rel = self.loss_matrix_rel[k](total_loss)
                total_loss_2_rel = self.aggregate_neighbors(
                    beta_rel_tilde, total_loss_1_rel, mode=self.args.neighbor_mode
                )
                total_loss_3_rel = total_loss_2_rel * alpha_1
                total_loss_4_rel = self.loss_output_rel[k](total_loss_3_rel.relu())

                total_loss_1_pre = self.loss_matrix_pre[k](total_loss)
                total_loss_2_pre = self.aggregate_neighbors(
                    beta_pre_tilde, total_loss_1_pre, mode=self.args.neighbor_mode
                )
                total_loss_3_pre = total_loss_2_pre * alpha_1
                total_loss_4_pre = self.loss_output_pre[k](total_loss_3_pre.relu())

                total_loss_1_sub = self.loss_matrix_sub[k](total_loss)
                total_loss_2_sub = self.aggregate_neighbors(
                    beta_sub_tilde, total_loss_1_sub, mode=self.args.neighbor_mode
                )
                total_loss_3_sub = total_loss_2_sub * alpha_1
                total_loss_4_sub = self.loss_output_sub[k](total_loss_3_sub.relu())

                total_loss = total_loss + total_loss_4_rel
                total_loss = total_loss + total_loss_4_pre
                total_loss = total_loss + total_loss_4_sub

            total_loss = total_loss.relu()

            corr_f = corr.float()[:, None, None]
            h = h + corr_f * total_gain - (1.0 - corr_f) * total_loss
            learn_count = learn_count + ((corr_f * total_gain) > 0).any(-1).long()
            feed_dict['learn_count'] = learn_count

            try:
                master_all_after = self.know_master_proj(h).squeeze(-1).detach().cpu().numpy()
            except Exception:
                master_all_after = None

            action_arr = None
            if 'action_onehot' in locals():
                try:
                    action_arr = action_onehot.detach().cpu().numpy()
                except Exception:
                    action_arr = None
            reward_arr = None
            if 'reward_t' in locals():
                try:
                    reward_arr = reward_t.detach().cpu().numpy()
                except Exception:
                    reward_arr = None

            if do_log:
                tmp_list = logs.pop('_case_tmp', [])
                for rec in tmp_list:
                    b_local = rec['sample']
                    t_idx = rec['t_idx']
                    if t_idx is None:
                        continue
                    if master_all_after is not None:
                        m_a = float(master_all_after[b_local, t_idx])
                        rec['master_after'] = m_a
                        rec['master_delta'] = m_a - (rec['master_before'] if rec['master_before'] is not None else 0.0)
                    if action_arr is not None:
                        rec['action_onehot'] = action_arr[b_local].tolist()
                        rec['action_idx'] = int(np.argmax(action_arr[b_local]).item())
                    if reward_arr is not None:
                        rec['reward'] = float(reward_arr[b_local])
                    try:
                        rec['learn_count_after'] = learn_count.detach().cpu().numpy()[b_local].tolist()
                    except Exception:
                        rec['learn_count_after'] = None
                    logs.setdefault('case_studies', []).append(rec)
                logs['_case_tmp'] = []

            if i != S - 1:
                new_know = knows[:, i + 1]
                new_time = times[:, i + 1]

                new_know_index = new_know[:, :, None].expand(B, K, KH)
                new_target_h = h.gather(-2, new_know_index)
                total_target_h = torch.cat([target_h, new_target_h], -2)
                total_know_index = torch.cat([know_index, new_know_index], -2)

                new_prob_emb = prob_embedding[:, i + 1]
                new_know_emb = know_embedding[:, i + 1].sum(-2)
                new_know_emb = new_know_emb / (new_know > 0).sum(-1, True).clamp(1)

                new_know_prob_emb = torch.cat([new_know_emb, new_prob_emb], -1)
                total_know_prob_emb = torch.cat(
                    [know_prob_emb, new_know_prob_emb], -1
                )
                total_know_prob_emb_1 = total_know_prob_emb.unsqueeze(-2).expand(
                    B, 2 * K, 4 * DH
                )

                learn_input = torch.cat(
                    [total_know_prob_emb_1, total_target_h], -1
                )  # [B, 2*K, 4*DH+KH]
                decision = self.decision_mlp(learn_input)  # [B, 2*K, 2]
                decision_gumbel_mask = F.gumbel_softmax(
                    decision, tau=self.args.tau, hard=True, dim=-1
                )
                decision_gumbel_mask_1 = decision_gumbel_mask[:, :, :1]
                decision_gumbel_mask_2 = decision_gumbel_mask[:, :, 1:]

                learn = self.learn_mlp(learn_input)
                learn_1 = torch.zeros_like(learn)
                learn_2 = torch.zeros_like(h)
                learn_3 = learn * decision_gumbel_mask_1 + learn_1 * decision_gumbel_mask_2
                total_learn = learn_2.scatter(-2, total_know_index, learn_3)

                for k in range(self.args.k_hop):
                    total_learn_1_rel = self.learn_matrix_rel[k](total_learn)
                    total_learn_2_rel = self.aggregate_neighbors(
                        beta_rel_tilde, total_learn_1_rel, mode=self.args.neighbor_mode
                    )
                    total_learn_3_rel = total_learn_2_rel
                    total_learn_4_rel = self.learn_output_rel[k](
                        total_learn_3_rel.relu()
                    )

                    total_learn_1_pre = self.learn_matrix_pre[k](total_learn)
                    total_learn_2_pre = self.aggregate_neighbors(
                        beta_pre_tilde, total_learn_1_pre, mode=self.args.neighbor_mode
                    )
                    total_learn_3_pre = total_learn_2_pre
                    total_learn_4_pre = self.learn_output_pre[k](
                        total_learn_3_pre.relu()
                    )

                    total_learn_1_sub = self.learn_matrix_sub[k](total_learn)
                    total_learn_2_sub = self.aggregate_neighbors(
                        beta_sub_tilde, total_learn_1_sub, mode=self.args.neighbor_mode
                    )
                    total_learn_3_sub = total_learn_2_sub
                    total_learn_4_sub = self.learn_output_sub[k](
                        total_learn_3_sub.relu()
                    )

                    total_learn = total_learn + total_learn_4_rel
                    total_learn = total_learn + total_learn_4_pre
                    total_learn = total_learn + total_learn_4_sub

                total_learn = total_learn.relu()

                if hasattr(self, 'adjust_total_learn') and not getattr(self.args, 'no_rl', False):
                    atm = self._atmosphere(h, probs, i)  # [B,NK,KH]
                    master_val, diff_head = self._master_and_diff(h, know, prob_emb, know_emb)
                    match = master_val - diff_head
                    atm_m = self._atm_master(atm, know)

                    if i == 0:
                        time_norm = torch.zeros_like(master_val)
                    else:
                        delta_t = (time - times[:, i - 1]).clamp(min=0).float()
                        time_norm = delta_t / (delta_t.mean().clamp_min(1.0))

                    feat_rl = torch.stack(
                        [master_val, diff_head, atm_m, match, time_norm], dim=-1
                    )

                    qvals = self.q_net(feat_rl.detach())  # [B,3]
                    eps = self.args.epsilon if self.training else 0.0
                    action_onehot = self._epsilon_greedy(qvals, eps)  # [B,3]

                    total_learn = self.adjust_total_learn(
                        h, atm, total_learn, action_onehot
                    )

                    reward_t = self._reward(
                        match, atm_m, time_norm, action_onehot
                    ).detach()

                    history_gain = (h - h_initial).clamp(min=0)

                    learn_kernel_para_1 = learn_kernel_para.unsqueeze(0).expand(B, NK, KH)
                    forget_kernel_para_1 = forget_kernel_para.unsqueeze(0).expand(B, NK, KH)

                    if getattr(self.args, 'no_time', False):
                        learn_kernel_para = torch.zeros_like(learn_kernel_para)
                        forget_kernel_para = torch.zeros_like(forget_kernel_para)

                    delta_time = (new_time - time).clamp(0).float()[:, None, None]

                    learn_exp = (
                        -(learn_count[:, :, None].float() + 1)
                        * delta_time
                        * learn_kernel_para_1
                    ).exp()
                    forget_exp = (
                        -(learn_count[:, :, None].float() + 1)
                        * delta_time
                        * forget_kernel_para_1
                    ).exp()

                    h = h + (1 - learn_exp) * total_learn
                    gain_after_forget = history_gain * forget_exp * (total_learn == 0).all(-1, True)
                    h = h - (history_gain - gain_after_forget) * (total_learn == 0).all(-1, True)

                    learn_count = learn_count + (total_learn > 0).any(-1).long()

                    new_prob_emb = prob_embedding[:, i + 1]
                    new_know = knows[:, i + 1]
                    new_know_emb = know_embedding[:, i + 1].sum(-2)
                    new_know_emb = new_know_emb / (new_know > 0).sum(-1, True).clamp(1)

                    atm_next = self._atmosphere(h, probs, i + 1)
                    master_next, diff_head_next = self._master_and_diff(
                        h, new_know, new_prob_emb, new_know_emb
                    )
                    match_next = master_next - diff_head_next
                    atm_m_next = self._atm_master(atm_next, new_know)

                    if i + 1 == S - 1:
                        time_norm_next = torch.zeros_like(master_next)
                    else:
                        delta_t_next = (times[:, i + 1] - time).clamp(min=0).float()
                        time_norm_next = delta_t_next / (delta_t_next.mean().clamp_min(1.0))

                    feat_next = torch.stack(
                        [master_next, diff_head_next, atm_m_next, match_next, time_norm_next],
                        dim=-1
                    )
                    with torch.no_grad():
                        q_next = self.q_target(feat_next)
                        max_next = q_next.max(dim=-1).values
                        target_q = reward_t + self.args.gamma * max_next

                    q_sa = (qvals * action_onehot).sum(-1)
                    td_loss = F.mse_loss(q_sa, target_q, reduction='mean')

                    if 'q_losses' not in feed_dict:
                        feed_dict['q_losses'] = []
                    feed_dict['q_losses'].append(td_loss)
                else:
                    history_gain = (h - h_initial).clamp(0)

                    learn_kernel_para_1 = learn_kernel_para.unsqueeze(0).expand(B, NK, KH)
                    forget_kernel_para_1 = forget_kernel_para.unsqueeze(0).expand(B, NK, KH)

                    delta_time = (new_time - time).clamp(0).float()[:, None, None]

                    learn_exp = (
                        -(learn_count[:, :, None].float() + 1)
                        * delta_time
                        * learn_kernel_para_1
                    ).exp()
                    forget_exp = (
                        -(learn_count[:, :, None].float() + 1)
                        * delta_time
                        * forget_kernel_para_1
                    ).exp()

                    h = h + (1 - learn_exp) * total_learn
                    gain_after_forget = history_gain * forget_exp * (total_learn == 0).all(-1, True)
                    h = h - (history_gain - gain_after_forget) * (total_learn == 0).all(-1, True)

                    learn_count = learn_count + (total_learn > 0).any(-1).long()

        scores = torch.stack(scores, -1)  # [B, S]
        feed_dict['scores'] = scores[:, 1:][feed_dict['filt']]

        if do_log and logs is not None:
            try:
                if not hasattr(self, 'collected_logs') or self.collected_logs is None:
                    self.collected_logs = {'case_studies': []}
                batch_cases = logs.get('case_studies', [])
                if batch_cases:
                    self.collected_logs.setdefault('case_studies', []).extend(batch_cases)
                print(f"[Model] collected_logs len now: {len(self.collected_logs['case_studies'])}")
            except Exception as e:
                print(f"[Model] warning: failed to copy logs to collected_logs: {e}")
        else:
            if not hasattr(self, 'collected_logs'):
                self.collected_logs = {'case_studies': []}

        if 'q_losses' in feed_dict and len(feed_dict['q_losses']) > 0:
            feed_dict['q_loss'] = torch.stack(feed_dict['q_losses']).mean()
        else:
            feed_dict['q_loss'] = torch.tensor(0.0, device=scores.device)


class DSKT(GraphStateKT):

    @staticmethod
    def parse_args(parser):
        super(DSKT, DSKT).parse_args(parser)

        parser.add_argument('--group_window', type=int, default=50)
        parser.add_argument('--top_k_state', type=int, default=10)
        parser.add_argument('--w_group', type=float, default=0.1)

        parser.add_argument('--scale_careful', type=float, default=1.0)
        parser.add_argument('--scale_try', type=float, default=0.6)
        parser.add_argument('--scale_giveup', type=float, default=0.0)

        parser.add_argument('--use_diff', action='store_true', default=True)
        parser.add_argument('--q_hidden', type=int, default=32)
        parser.add_argument('--gamma', type=float, default=0.95)
        parser.add_argument('--lambda_q', type=float, default=0.1)

        parser.add_argument('--rew', type=float, default=0.5)

        parser.add_argument('--target_tau', type=float, default=0.01)
        parser.add_argument('--target_update_every', type=int, default=50)
        parser.add_argument('--lr_q', type=float, default=5e-4,
                            help='Learning rate for Q network.')
        parser.add_argument('--clip_grad', type=float, default=1.0,
                            help='Gradient clipping value for training.')
        parser.add_argument('--no_rl', action='store_true',
                            help='Disable RL scaling/TD loss.')
        parser.add_argument('--no_atm', action='store_true',
                            help='Disable atmosphere (group+team) features.')
        parser.add_argument('--no_group', action='store_true',
                            help='Disable group atmosphere (same-question window).')
        parser.add_argument('--no_team', action='store_true',
                            help='Disable team atmosphere (top-k state sim).')

    def __init__(self, args):
        super().__init__(args)

        self.action_policy = nn.Sequential(
            nn.Linear(3, 16), nn.ReLU(),
            nn.Linear(16, 3)  # 0=careful, 1=try, 2=giveup
        )

        self.q_net = nn.Sequential(
            nn.Linear(5, self.args.q_hidden), nn.ReLU(),
            nn.Linear(self.args.q_hidden, 3)  # 0=careful, 1=try, 2=giveup
        )
        self.q_target = deepcopy(self.q_net)
        for p in self.q_target.parameters():
            p.requires_grad = False

        self._epsilon = self.args.epsilon
        self._rl_step = 0
        self.rew = args.rew

    def _group_weights(self, probs, step):
        B, S = probs.shape

        if getattr(self.args, 'no_group', False):
            return torch.zeros(B, B, device=probs.device)

        L = max(0, step - self.args.group_window + 1)
        hist = probs[:, L:step + 1]  # [B,W]
        if hist.size(1) == 0:
            return torch.full((B, B), 1.0 / B, device=probs.device)

        eq = (hist[:, None, :, None] == hist[None, :, None, :])  # [B,B,W,W]
        sim = eq.any(dim=(-1, -2)).float()                       # [B,B]
        sim.fill_diagonal_(0.0)
        row_sum = sim.sum(1, keepdim=True).clamp_min(1.0)
        return sim / row_sum

    @torch.no_grad()
    def _team_weights(self, h):
        B, NK, KH = h.shape

        if getattr(self.args, 'no_team', False) or self.args.top_k_state <= 0:
            return torch.zeros(B, B, device=h.device)

        x = F.normalize(h.reshape(B, -1), dim=-1)  # [B,NK*KH]
        sim = x @ x.t()                            # [B,B]
        sim.fill_diagonal_(-1e9)

        top_k = min(self.args.top_k_state, sim.size(1))
        vals, idx = sim.topk(top_k, dim=1)
        mask = torch.zeros_like(sim)
        mask.scatter_(1, idx, 1.0)

        sim = torch.clamp(sim, min=0.0) * mask
        row_sum = sim.sum(1, keepdim=True).clamp_min(1.0)
        return sim / row_sum

    @torch.no_grad()
    def _atmosphere(self, h, probs, step):
        if getattr(self.args, 'no_atm', False):
            return torch.zeros_like(h)

        Wg = self._group_weights(probs, step)  # [B,B]
        Wt = self._team_weights(h)             # [B,B]

        group_h = torch.einsum('bi,ink->bnk', Wg, h)
        team_h = torch.einsum('bi,ink->bnk', Wt, h)

        return self.args.w_group * group_h + (1 - self.args.w_group) * team_h

    def _master_and_diff(self, h_like, know, prob_emb, know_emb):
        B, NK, KH = h_like.shape
        master_all = self.know_master_proj(h_like).squeeze(-1)   # [B,NK]
        m_sel = master_all.gather(-1, know).masked_fill(know == 0, 0).sum(-1)
        denom = (know > 0).sum(-1).clamp_min(1)
        master = m_sel / denom                                   # [B]

        feat = torch.cat([know_emb, prob_emb], -1)               # [B,2*DH]
        diff = self.prob_diff_mlp(feat).squeeze(-1)              # [B]

        if getattr(self.args, 'no_diff', False):
            diff = torch.zeros_like(diff)

        return master, diff

    def _atm_master(self, atm, know):
        master_all = self.know_master_proj(atm).squeeze(-1)      # [B,NK]
        m_sel = master_all.gather(-1, know).masked_fill(know == 0, 0).sum(-1)
        denom = (know > 0).sum(-1).clamp_min(1)
        return m_sel / denom                                     # [B]

    def adjust_total_learn(self, h, atm, total_learn, action_onehot):
        B, NK, KH = h.shape
        a_c = action_onehot[:, 0:1].view(B, 1, 1)
        a_t = action_onehot[:, 1:2].view(B, 1, 1)
        a_g = action_onehot[:, 2:3].view(B, 1, 1)

        scale = (
            self.args.scale_careful * a_c +
            self.args.scale_try * a_t +
            self.args.scale_giveup * a_g
        )

        tl_scaled = scale * total_learn
        out = tl_scaled
        return out.clamp(min=-1.0, max=1.0)

    def aggregate_neighbors(self, beta, x, mode="topk", epsilon=0.1):
        if mode == "topk":
            out = beta.matmul(x)
        elif mode == "softmax":
            attn = torch.softmax(beta, dim=-1)
            out = attn.matmul(x)
        elif mode == "epsilon":
            mask = (beta > epsilon).float()
            masked_beta = beta * mask
            norm_beta = masked_beta / (masked_beta.sum(dim=-1, keepdim=True) + 1e-8)
            out = norm_beta.matmul(x)
        elif mode == "learnable_k":
            if not hasattr(self, "neighbor_gate"):
                self.neighbor_gate = nn.Parameter(torch.ones(1, device=beta.device))
            gate = torch.sigmoid(self.neighbor_gate)
            out = (gate * beta).matmul(x)
        else:
            raise ValueError(f"Unknown neighbor mode {mode}")
        return out

    def _epsilon_greedy(self, qvals, eps):
        B = qvals.size(0)
        if eps <= 0:
            a = qvals.argmax(dim=-1)
        else:
            rand_mask = (torch.rand(B, device=qvals.device) < eps)
            greedy = qvals.argmax(dim=-1)
            random_a = torch.randint(0, 3, (B,), device=qvals.device)
            a = torch.where(rand_mask, random_a, greedy)
        return F.one_hot(a, num_classes=3).float()

    def _reward(self, match, atm_m, time_norm, action_onehot):
        match_n = torch.tanh(match)
        atm_n = torch.tanh(atm_m)

        a_c, a_t, a_g = action_onehot[:, 0], action_onehot[:, 1], action_onehot[:, 2]

        careful_bonus = match_n + atm_n
        giveup_bonus = -(match_n + atm_n)

        bonus = careful_bonus * a_c + self.rew * a_t + giveup_bonus * a_g
        return bonus
