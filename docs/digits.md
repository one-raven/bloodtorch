# Reading digits with filters

`examples/mnist` has two models that read handwritten digits. The plain one treats an image as a list of 784 numbers. The other slides small **filters** over it, which is called **convolution**, and makes about a quarter as many mistakes with half the weights.

```sh
tools/fetch_mnist.sh
blood build mnist.main -o ./mnist-train
./mnist-train data              # the plain model
./mnist-train --filters data    # the one with filters, on the GPU if there is one
./mnist-train --cpu --filters data
./mnist-train read photo.jpg    # which digit is in your own picture
```

| | Weights | Right, of 10,000 test images | Time for each of 5 passes |
|---|---|---|---|
| Plain | 101,770 | 9,774 (97.74%) | 0.1 s |
| Filters | 50,186 | 9,944 (99.44%) | 0.5 s on the GPU, 2.8 s without |

The GPU and CPU round a little differently, so they end up with slightly different weights. The CPU's get 9,939 right. That gap is luck, not skill.

## How it works

To the plain model, two neighbouring pixels are no more related than two in opposite corners. If a digit moves a little, it has to learn it again.

1. **A filter is 3 x 3 weights.** It's laid over every place in the image in turn, multiplied with the 9 pixels there and added up. So one filter might give large numbers wherever there's a vertical edge. The same 9 weights are used everywhere, which is why there are so few.
2. **The first layer has 32 filters**, and turns one image into 32: where each filter found its pattern.
3. **Pooling keeps the largest number in each 2 x 2 square**, which halves the height and width. A pattern still counts if it moves by a pixel.
4. **The second layer has 64 filters**, each looking at all 32 images at once. They find patterns of patterns, such as a corner or a loop. Pooling again leaves 64 images of 7 x 7.
5. **An ordinary linear layer** turns those 3,136 numbers into a score for each digit.

The library parts are `nn.Conv2d` and `Tape.max_pool2d`. They take images as `images x channels x height x width` and keep weights the way PyTorch does, so either can load the other's.

### Why convolution is a matrix product

Every place in the image needs the same sum with different pixels. So `bloodtorch/images.blood` writes out all the patches side by side as one big matrix, multiplies it by the filters once, and leaves the hard work to Apple's matrix code. To work backwards, it adds each patch's gradient back where the patch came from.

## Bending the training images

MNIST's digits are all centred and about the same size, and yours may lean. So with `--filters`, every training image is bent a little each time it's used: turned by up to 15 degrees, resized by up to 15%, and moved by up to 2 pixels. The model never sees quite the same image twice, and learns that a tilted 4 is still a 4. This is called **augmentation**, and `bent.blood` does it in about 0.1 seconds a pass.

These were compared in PyTorch on 5,000 held-back training images, three runs each. The bent ones were turned by up to 20 degrees:

| Trained on | Held-back images right | The same images, bent |
|---|---|---|
| MNIST as it is | 99.1 to 99.3% | 93.6 to 94.3% |
| Up to 10 degrees, 10% and 1 pixel | 99.2 to 99.3% | 96.9 to 97.2% |
| Up to 15 degrees, 15% and 2 pixels | 99.1 to 99.3% | 98.4% |

Ten passes instead of five got the last row to 99.4 to 99.5% and 98.9%, for twice the time.

## Reading your own pictures

Write a digit on paper and take a photo, or draw one in any drawing app, then:

```sh
./mnist-train read photo.jpg
```

It prints the three likeliest digits, and draws what the model was given, so you can see what went wrong if it did. Give it several pictures to get a line for each. It uses the model with filters, so train that one first.

The model has only seen MNIST's tidy images, so [`picture.blood`](../examples/mnist/picture.blood) makes a picture look like one:

1. **Shrink it** to 400 pixels by averaging, which smooths out noise.
2. **Find the ink** by comparing each place with the paper near it, not with the whole page. Otherwise a shadow counts as ink. The ink can be darker or lighter than the paper.
3. **Wipe specks** much smaller than the biggest patch of ink.
4. **Scale the digit** to 20 pixels and put the middle of its ink in the middle of 28 x 28, which is how MNIST was made.

`tools/check_pictures.py` tests it with 300 MNIST test digits, enlarged and placed anywhere on a bigger page:

| | Trained on MNIST as it is | Trained on bent images |
|---|---|---|
| Dark on white | 292 of 300 | 297 of 300 (99%) |
| Light on a dark board | 293 of 300 | 297 of 300 (99%) |
| A rough imitation of a photo: uneven light, faint pen, blur, noise and JPEG | 292 of 300 | 297 of 300 (99%) |
| The same, tilted by up to 25 degrees | 285 of 300 | 295 of 300 (98%) |

Before steps 1 to 3 were added, the first imitation photos got 93. It hasn't been tried on real photos of real handwriting, which could well do worse.

## Choosing the settings

5,000 training images were held back to compare settings in PyTorch, so the test images stayed out of it:

| Filters in each layer | Learning rate | Held-back images right, twice |
|---|---|---|
| 16 and 32 | 0.001 throughout | 98.40%, 98.54% |
| 16 and 32 | 0.001, falling to zero | 98.80%, 98.82% |
| 16 and 32 | 0.003, falling to zero | 98.92%, 98.96% |
| 32 and 64 | 0.001, falling to zero | 99.06%, 99.06% |
| 32 and 64 | 0.002, falling to zero | 99.12%, 99.14% |

## Does it match PyTorch?

PyTorch gets the same 9,944 from the weights Blood wrote. `blood test` checks the results and gradients of both operations against PyTorch's, and the GPU's against the CPU's.

**On the GPU**, a pass over the training images takes Blood 466 to 481 ms, and PyTorch 483. That's too close to call either one faster. Blood's time includes bending the images, which costs nothing extra, because the CPU does it while the GPU works on earlier batches. PyTorch's leaves bending out, and starts with every image already on the GPU. [Using the GPU](gpu.md#filters) says how it works.

**On the CPU**, on an M4 Max, without bending them on either side. PyTorch has two ways to lay out images in memory, and this is the faster one for it:

| Blood, up to 4 threads | PyTorch, 1 | PyTorch, 4 | PyTorch, 6 | PyTorch, 12 |
|---|---|---|---|---|
| 2.75 s | 6.32 s | 2.98 s | 2.84 s | **2.67 s** |

So Blood takes 8% less time with the same number of threads, and PyTorch wins by 3% if it uses 12. `tools/verify_filters.py` measures this.

These made the most difference to Blood's time on the CPU:

- **One matrix product for the whole batch**, instead of one for each image.
- **Copying whole images, not rows.** With padding that keeps the size, the numbers at one place in every patch are just the image, shifted.
- **Pooling without branches.** Which of four numbers is largest is hard to predict, and a wrong guess costs more than the comparison.
- **Pooling before `relu`**, which gives the same answer on a quarter of the numbers. PyTorch's times include this too.

## Limits

- **It only knows digits like MNIST's**: 28 x 28, centred, light on dark. It always picks one, even for a letter.
- **`read` expects one digit on a plain background.** Lines on the paper, a table's edge or a second digit all count as ink. It opens PNG, JPEG, WebP, GIF and BMP files, but not HEIC, which iPhones use unless you choose "Most Compatible" in the camera's settings.
- **Filters are square**, and pooling takes no padding.
