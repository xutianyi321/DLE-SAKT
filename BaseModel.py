import torch.nn.functional as F
import torch.nn as nn
from utils import *
from metric import *
from collections import defaultdict
from utils import get_performance
import numpy as np
from copy import deepcopy
import torch
import tqdm
import random
import time


class BaseModel(nn.Module):

    @staticmethod
    def parse_args(parser):
        parser.add_argument('--lr', type=float, default=0.001,
                            help='Learning rate.')
        parser.add_argument('--l2', type=float, default=0.000,
                            help='L2 regularization.')
        parser.add_argument('--device', type=str, default='cuda:0',
                            help='Device used during training.')
        parser.add_argument('--epoch', type=int, default=50,
                            help='Maximum number of training epochs.')
        parser.add_argument('--early_stop', type=int, default=5,
                            help='Early stopping patience.')
        parser.add_argument('--bar', type=int, default=1,
                            help='Show tqdm bar or not.')
        parser.add_argument('--batch_size', type=int, default=128,
                            help='Batch size.')
        parser.add_argument('--save_model', type=int, default=0,
                            help='Save model or not.')
        parser.add_argument('--eps_start', type=float, default=0.6,
                            help='Initial epsilon for exploration.')
        parser.add_argument('--eps_end', type=float, default=0.05,
                            help='Final epsilon after decay.')
        parser.add_argument('--epoch_decay_eps', type=int, default=50,
                            help='Epochs over which epsilon decays.')

    @staticmethod
    def preprocess(data, mode):
        return data

    def __init__(self, args):
        super(BaseModel, self).__init__()
        self.name = self._get_name()
        self.args = args

    def get_feed_dict(self, batch, mode):
        feed_dict = dict()
        feed_dict['mode'] = mode
        feed_dict['probs'] = feature2tensor(batch, 0, 'int', 2).to(self.args.device)
        feed_dict['knows'] = feature2tensor(batch, 1, 'int', 3).to(self.args.device)
        feed_dict['corrs'] = feature2tensor(batch, 2, 'bool', 2).to(self.args.device)
        feed_dict['times'] = feature2tensor(batch, 3, 'int', 2).to(self.args.device)
        feed_dict['lags'] = feature2tensor(batch, 4, 'int', 2).to(self.args.device)
        feed_dict['filt'] = feed_dict['probs'][:, 1:] > 0
        feed_dict['labels'] = feed_dict['corrs'][:, 1:][feed_dict['filt']]
        return feed_dict

    def forward(self, _):
        raise NotImplementedError

    def loss(self, feed_dict):
        scores = feed_dict['scores']
        labels = feed_dict['labels']
        q_loss = feed_dict.get('q_loss', torch.tensor(0.0, device=scores.device))
        bce = F.binary_cross_entropy(scores, labels.float())
        total = bce + self.args.lambda_q * q_loss
        feed_dict['total_loss'] = total
        return total

    def evaluate(self, eval_paras, mode):
        eval_funcs = {'AUC': AUC, 'ACC': ACC}
        eval_dict = {}
        for key in eval_funcs:
            eval_dict[key] = eval_funcs[key](eval_paras)
        return eval_dict

    def train_an_epoch(self, data):
        self.train()
        train_loss_list = []
        total_loss_sum = 0.0
        q_loss_sum = 0.0
        batch_count = 0

        random.shuffle(data)
        if self.args.bar:
            dataset_bar = tqdm.tqdm(
                range(0, len(data), self.args.batch_size),
                leave=False, ncols=50, mininterval=1
            )
        else:
            dataset_bar = range(0, len(data), self.args.batch_size)

        for i in dataset_bar:
            self.optim.zero_grad()
            batch = data[i:i + self.args.batch_size]
            feed_dict = self.get_feed_dict(batch, 'train')
            feed_dict['mark'] = i

            self.forward(feed_dict)
            loss = self.loss(feed_dict)

            total_loss_sum += float(feed_dict.get('total_loss', torch.tensor(0.0)))
            q_loss_sum += float(feed_dict.get('q_loss', torch.tensor(0.0)))
            train_loss_list.append(loss.item())
            batch_count += 1

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.args.clip_grad)
            self.optim.step()

        avg_train_loss = float(np.mean(train_loss_list)) if train_loss_list else 0.0
        avg_total_loss = total_loss_sum / max(batch_count, 1)
        avg_q_loss = q_loss_sum / max(batch_count, 1)

        print(
            f"Epoch finished. "
            f"Avg Training Loss: {avg_train_loss:.4f}, "
            f"Avg Total Loss: {avg_total_loss:.4f}, "
            f"Avg Q Loss: {avg_q_loss:.4f}"
        )

        return avg_train_loss, avg_total_loss, avg_q_loss

    def eval_an_epoch(self, data, mode='valid'):
        eval_paras_name = {
            'AUC': ['scores', 'labels'],
            'ACC': ['scores', 'labels'],
        }

        eval_paras = {}
        for key in eval_paras_name:
            for name in eval_paras_name[key]:
                eval_paras[name] = []

        self.eval()
        with torch.no_grad():
            if self.args.bar:
                dataset_bar = tqdm.tqdm(
                    range(0, len(data), self.args.batch_size),
                    leave=False, ncols=50, mininterval=1
                )
            else:
                dataset_bar = range(0, len(data), self.args.batch_size)

            for i in dataset_bar:
                batch = data[i:i + self.args.batch_size]
                feed_dict = self.get_feed_dict(batch, mode)
                self.forward(feed_dict)

                for name in eval_paras:
                    if name in feed_dict:
                        eval_paras[name].append(feed_dict[name])

            eval_dict = self.evaluate(eval_paras, mode)

        return eval_dict

    def get_optimizer(self):
        q_params, base_params = [], []
        for n, p in self.named_parameters():
            if n.startswith('q_net') or n.startswith('q_target'):
                q_params.append(p)
            else:
                base_params.append(p)

        lr_q = getattr(self.args, 'lr_q', self.args.lr)

        return torch.optim.Adam([
            {'params': base_params, 'lr': self.args.lr, 'weight_decay': self.args.l2},
            {'params': q_params,   'lr': lr_q,          'weight_decay': 0.0},
        ])

    def to(self, device):
        self.args.device = device
        self.device = device
        return super(BaseModel, self).to(device)

    def fit(self, train_set, valid_set, order, repeat):
        self.optim = self.get_optimizer()
        valid_metric = float('-inf')
        stop_counter = 0

        eval_dict = self.eval_an_epoch(valid_set)
        log = ''
        for key in eval_dict:
            log += '{}: {:.4f}, '.format(key, eval_dict[key])
        print('Evaluation before training:', end=' ')
        print(log)

        best_model = deepcopy(self)
        best_eval = deepcopy(eval_dict)

        try:
            for epo in range(self.args.epoch):
                if hasattr(self, '_epsilon'):
                    frac = min(1.0, (epo + 1) / float(self.args.epoch_decay_eps))
                    self._epsilon = (
                        self.args.eps_start +
                        (self.args.eps_end - self.args.eps_start) * frac
                    )

                print('Epoch {0:03d}'.format(epo), end=' ')

                train_loss, total_loss, q_loss = self.train_an_epoch(train_set)
                eval_dict = self.eval_an_epoch(valid_set)
                log = (
                    f'train_loss: {train_loss:.4f}, '
                    f'total_loss: {total_loss:.4f}, '
                    f'q_loss: {q_loss:.4f}, '
                )
                log += performance_str(eval_dict)
                print(log, end=' ')

                metric_total = get_performance(eval_dict)
                if metric_total > valid_metric:
                    valid_metric = metric_total
                    best_model = deepcopy(self)
                    best_eval = deepcopy(eval_dict)
                    stop_counter = 0
                    print('* {:.4f}'.format(metric_total), end='')
                else:
                    stop_counter += 1
                print()

                if hasattr(self, '_rl_step'):
                    self._rl_step += 1
                    if self._rl_step % self.args.target_update_every == 0:
                        with torch.no_grad():
                            if hasattr(self, 'q_target') and hasattr(self, 'q_net'):
                                for p_t, p in zip(
                                    self.q_target.parameters(),
                                    self.q_net.parameters()
                                ):
                                    p_t.data.mul_(1.0 - self.args.target_tau).add_(
                                        self.args.target_tau * p.data
                                    )

                if stop_counter == self.args.early_stop or epo == self.args.epoch - 1:
                    print('Training stopped.')
                    print('valid:\t', performance_str(best_eval))
                    if self.args.save_model:
                        file_path = (
                            'log/' + self.args.dataset + '/' +
                            type(best_model).__name__ + '/' +
                            str(repeat) + '_' + str(order) + '.mdl'
                        )
                        torch.save(deepcopy(best_model).to('cpu'), file_path)
                    return best_model, best_eval

        except KeyboardInterrupt:
            print('Early stopped manually.')
            print('Training stopped.')
            print('valid:\t', performance_str(best_eval))
            if self.args.save_model:
                file_path = (
                    'log/' + self.args.dataset + '/' +
                    type(best_model).__name__ + '/' +
                    str(repeat) + '_' + str(order) + '.mdl'
                )
                torch.save(deepcopy(best_model).to('cpu'), file_path)
            return best_model, best_eval

    def test(self, test_set):
        eval_dict = self.eval_an_epoch(test_set, 'test')
        print('test:\t', performance_str(eval_dict))
        return eval_dict
