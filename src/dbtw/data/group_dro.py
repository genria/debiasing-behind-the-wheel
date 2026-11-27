import torch
from torch import nn


class GroupDRO(nn.Module):

#  step zise, how fast group weights change --> should adjust========================================================================================================================
    def __init__(self, step_size=0.0001):
        super().__init__()

        self.num_groups = 2
        self.step_size = step_size


         # initially both groups day and night have equal importance
        self.register_buffer(
            "log_group_weights", torch.full((self.num_groups,), torch.log(torch.tensor(float(self.num_groups))).item())

        )

    @property
    def group_weights(self):
        return torch.softmax(self.log_group_weights, dim=0)

    def compute_group_losses(
        self, per_image_loss_sum, per_image_fg_count, group_ids):
        group_losses = []
        group_present = []

        for g in range(self.num_groups):

            group_mask = group_ids == g      #identifying which image belong to which group

            group_loss_sum = per_image_loss_sum[group_mask].sum()

            group_fg_count = per_image_fg_count[group_mask].sum()

            group_loss = (
            group_loss_sum / group_fg_count.clamp(min=1))
           

            group_losses.append(group_loss)
            group_present.append(group_mask.any())   #record present gorpus

        return (
           torch.stack(group_losses),
           torch.stack(group_present)
        )


    @torch.no_grad()
    def update_group_weights(self, group_losses, group_present):

        if not group_present.all():
            return

        log_weights = (
           self.log_group_weights
           + self.step_size * group_losses.detach()
        )


# or instead of softmax, we can use exp and normalize, but this handles larger exponentials better
        self.log_group_weights.copy_(
            torch.log_softmax(log_weights, dim=0)
        )


    def forward(
        self,
        per_image_loss_sum,
        per_image_fg_count,
        group_ids
    ):
        group_losses, group_present = self.compute_group_losses(
            per_image_loss_sum,
            per_image_fg_count,
            group_ids
        )

        if self.training:
            self.update_group_weights(
                group_losses,
                group_present
            )


        active_weights = torch.softmax(
             self.log_group_weights.masked_fill(
             ~group_present, float("-inf")),dim=0
        )

        robust_loss = torch.sum(
        active_weights * group_losses
        )
        return robust_loss