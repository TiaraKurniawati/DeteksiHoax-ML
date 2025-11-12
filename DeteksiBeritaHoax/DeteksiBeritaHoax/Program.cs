using System;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace DeteksiBeritaHoax
{
    class BeritaData
    {
        [LoadColumn(0)] public string Judul { get; set; }
        [LoadColumn(1)] public string Isi { get; set; }
        [LoadColumn(2)] public string Label { get; set; }
    }

    class BeritaPrediksi
    {
        [ColumnName("PredictedLabel")] public string Prediksi { get; set; }
    }

    class Program
    {
        static void Main(string[] args)
        {
            var mlContext = new MLContext();

            // Load dataset berita (pastikan file dataset_berita.csv ada di folder proyek)
            var data = mlContext.Data.LoadFromTextFile<BeritaData>(
                path: "dataset_berita.csv",
                hasHeader: true,
                separatorChar: ',');

            // Pipeline untuk transformasi teks dan training model
            var pipeline = mlContext.Transforms.Text.FeaturizeText(
                    outputColumnName: "Features",
                    inputColumnName: nameof(BeritaData.Isi))
                .Append(mlContext.Transforms.Conversion.MapValueToKey(
                    outputColumnName: "LabelKey",
                    inputColumnName: nameof(BeritaData.Label)))
                .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy(
                    labelColumnName: "LabelKey",
                    featureColumnName: "Features"))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            // Latih model
            var model = pipeline.Fit(data);

            // Evaluasi model
            var predictions = model.Transform(data);
            var metrics = mlContext.MulticlassClassification.Evaluate(predictions, "LabelKey");

            Console.WriteLine($"Accuracy: {metrics.MicroAccuracy:P2}");
            mlContext.Model.Save(model, data.Schema, "model_hoax.zip");
            Console.WriteLine("Model saved as model_hoax.zip");
        }
    }
}
