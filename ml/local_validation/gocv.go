// 画像前処理

package main

import (
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"strings"
)

// パラメータ
const (
	THRESHOLD   = 128 // 白過ぎたら値を上げる
	NAME        = "yumemaru"
	OUTPUT_PATH = "local_validation/signature_sample/" + NAME + "/processed.jpg"
	// INPUT_PATH = "local_validation/signature_sample/" + NAME + ".jpg"
)

// 画像を読み込む
func loadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("画像を読み込めませんでした: %w", err)
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("画像を読み込めませんでした: %w", err)
	}
	return img, nil
}

// 画像をグレースケールに変換する
func toGrayscale(img image.Image) *image.Gray {
	bounds := img.Bounds()
	gray := image.NewGray(bounds)
	draw.Draw(gray, bounds, img, bounds.Min, draw.Src)
	return gray
}

// ２値化
func binarizeImage(img *image.Gray) *image.Gray {
	bounds := img.Bounds()
	binary := image.NewGray(bounds)
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			v := img.GrayAt(x, y).Y

			// TUNING : 画像が真っ白になってしまうときは128→190とか200とかに変更
			if v > THRESHOLD {
				binary.SetGray(x, y, color.Gray{Y: 255})
			} else {
				binary.SetGray(x, y, color.Gray{Y: 0})
			}
		}
	}
	return binary
}

// 余白をトリミングする
func trimMargins(img *image.Gray) *image.Gray {
	bounds := img.Bounds()
	minX, minY := bounds.Max.X, bounds.Max.Y
	maxX, maxY := bounds.Min.X, bounds.Min.Y

	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			if img.GrayAt(x, y).Y < 255 {
				if x < minX {
					minX = x
				}
				if y < minY {
					minY = y
				}
				if x > maxX {
					maxX = x
				}
				if y > maxY {
					maxY = y
				}
			}
		}
	}

	if minX > maxX || minY > maxY {
		return img
	}

	rect := image.Rect(minX, minY, maxX+1, maxY+1)
	return img.SubImage(rect).(*image.Gray)
}

// 画像をリサイズする
func resizeImage(img *image.Gray, width, height int) *image.Gray {
	srcBounds := img.Bounds()
	resized := image.NewGray(image.Rect(0, 0, width, height))

	srcW := srcBounds.Dx()
	srcH := srcBounds.Dy()
	for y := 0; y < height; y++ {
		srcY := srcBounds.Min.Y + y*srcH/height
		if srcY >= srcBounds.Max.Y {
			srcY = srcBounds.Max.Y - 1
		}
		for x := 0; x < width; x++ {
			srcX := srcBounds.Min.X + x*srcW/width
			if srcX >= srcBounds.Max.X {
				srcX = srcBounds.Max.X - 1
			}
			resized.SetGray(x, y, img.GrayAt(srcX, srcY))
		}
	}
	return resized
}

func saveImage(path string, img image.Image) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	ext := strings.ToLower(filepath.Ext(path))
	switch ext {
	case ".png":
		return png.Encode(f, img)
	default:
		return jpeg.Encode(f, img, &jpeg.Options{Quality: 95})
	}
}

func main() {
	img, err := loadImage("signature.jpg")
	if err != nil {
		fmt.Printf("エラー: %v\n", err)
		return
	}

	gray := toGrayscale(img)
	binary := binarizeImage(gray)
	trimmed := trimMargins(binary)
	resized := resizeImage(trimmed, 224, 224)

	if err := saveImage(OUTPUT_PATH, resized); err != nil {
		fmt.Printf("保存エラー: %v\n", err)
	}
}
