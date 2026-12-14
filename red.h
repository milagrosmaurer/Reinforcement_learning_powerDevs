#ifndef RED_H
#define RED_H

#include<torch/torch.h>

struct NetImpl : torch::nn::Module {
    NetImpl(int64_t in, int64_t hidden, int64_t out)
        : fc1(in, hidden), fc2(hidden, out) {
        // Registrar los submódulos para que sus parámetros se entrenen
        register_module("fc1", fc1);
        register_module("fc2", fc2);
    }

    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(fc1(x));
        return fc2(x);  
    }

    torch::nn::Linear fc1{nullptr}, fc2{nullptr};
};

TORCH_MODULE(Net);

#endif