const express = require("express");
const multer = require("multer");
const axios = require("axios");
const fs = require("fs");
const cors = require("cors");
const ffmpeg = require("fluent-ffmpeg");
const ffmpegPath = require("ffmpeg-static");
const sdk = require("microsoft-cognitiveservices-speech-sdk");
require("dotenv").config();

ffmpeg.setFfmpegPath(ffmpegPath);

const app = express();
const port = 5001;

// Enable CORS for all routes
app.use(
  cors({
    origin: "http://localhost:3000",
  })
);

// Configure multer to save files with .webm extension
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, "uploads/");
  },
  filename: (req, file, cb) => {
    const uniqueSuffix = Date.now() + "-" + Math.round(Math.random() * 1e9);
    cb(null, file.fieldname + "-" + uniqueSuffix + ".webm");
  },
});

const upload = multer({
  storage: storage,
  limits: { fileSize: 10 * 1024 * 1024 },
});

app.get("/api/Voice/get-speech-token", async (req, res, next) => {
  res.setHeader("Content-Type", "application/json");
  const speechKey = process.env.AZURE_SPEECH_KEY;
  const speechRegion = process.env.AZURE_REGION;

  if (
    !speechKey ||
    !speechRegion ||
    speechKey === "paste-your-speech-key-here" ||
    speechRegion === "paste-your-speech-region-here" ||
    !/^[a-z0-9-]+$/i.test(speechRegion)
  ) {
    res
      .status(400)
      .send("You forgot to add your speech key or region to the .env file.");
  } else {
    const headers = {
      headers: {
        "Ocp-Apim-Subscription-Key": speechKey,
        "Content-Type": "application/x-www-form-urlencoded",
      },
    };

    try {
      const tokenResponse = await axios.post(
        `https://${speechRegion}.api.cognitive.microsoft.com/sts/v1.0/issueToken`,
        null,
        headers
      );
      res.send({ token: tokenResponse.data, region: speechRegion });
    } catch (err) {
      res.status(401).send("There was an error authorizing your speech key.");
    }
  }
});

app.post("/api/Voice/upload", upload.single("file"), async (req, res) => {
  if (!req.file) {
    return res.status(400).send("No file uploaded.");
  }

  const webmFilePath = req.file.path;
  const wavFilePath = webmFilePath.replace(".webm", ".wav");
  console.log(`WebM file saved to: ${webmFilePath}`);

  // Convert webm to wav
  ffmpeg(webmFilePath)
    .toFormat("wav")
    .on("error", (err) => {
      console.error("Error converting file: ", err);
      res.status(500).send("Error processing audio file");
    })
    .on("end", async () => {
      console.log(`Converted to WAV: ${wavFilePath}`);

      try {
        const audioFile = fs.readFileSync(wavFilePath);

        const audioConfig = sdk.AudioConfig.fromWavFileInput(audioFile);
        // TODO: implement the speech to text with sdk
        // use sdk.SpeechConfig.fromSubscription to set speech key and region
        // set speechConfig.speechRecognitionLanguage to 'en-US'
        // create SpeechRecognizer object
        // call recognizeOnceAsync to get result and set the result to the response
        const speechConfig = sdk.SpeechConfig.fromSubscription(
          process.env.AZURE_SPEECH_KEY,
          process.env.AZURE_REGION
        );
        speechConfig.speechRecognitionLanguage = "en-US";
        const recognizer = new sdk.SpeechRecognizer(speechConfig, audioConfig);

        recognizer.recognizeOnceAsync(
          (result) => {
            console.log(`Recognition result: ${result.text}`);
            res.json({ text: result.text });
          },
          (err) => {
            console.error("Error recognizing speech:", err);
            res.status(500).send("Error recognizing speech");
          }
        );

        // The following is doing same with Restful call rather than SDK.
        //   const response = await axios({
        //   method: 'post',
        //   url: `https://${process.env.AZURE_REGION}.stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1?language=en-US`,
        //   headers: {
        //     'Content-Type': 'audio/wav',
        //     'Ocp-Apim-Subscription-Key': process.env.AZURE_SPEECH_KEY
        //   },
        //   data: audioFile
        // });
        // console.log("The response is " + JSON.stringify(response.data))
        //
        // res.json(response.data);
      } catch (error) {
        console.error("Error processing audio file:", error);
        res.status(500).send("Error processing audio file");
      }
    })
    .save(wavFilePath);
});

app.post('/api/Voice/translate', upload.single('file'), async (req, res) => {
  if (!req.file) {
    return res.status(400).send('No file uploaded.');
  }

  const webmFilePath = req.file.path;
  const wavFilePath = webmFilePath.replace('.webm', '.wav');
  console.log(`WebM file saved to: ${webmFilePath}`);

  // Convert webm to wav
  ffmpeg(webmFilePath)
    .toFormat('wav')
    .on('error', (err) => {
      console.error('Error converting file: ', err);
      res.status(500).send('Error processing audio file');
    })
    .on('end', async () => {
      console.log(`Converted to WAV: ${wavFilePath}`);

      try {
        const audioFile = fs.readFileSync(wavFilePath);
        const audioConfig = sdk.AudioConfig.fromWavFileInput(audioFile);
        // Use SpeechTranslationConfig for translation
        const speechConfig = sdk.SpeechTranslationConfig.fromSubscription(
          process.env.AZURE_SPEECH_KEY,
          process.env.AZURE_REGION
        );
        speechConfig.speechRecognitionLanguage = 'zh-CN';
        speechConfig.addTargetLanguage('en');
        const recognizer = new sdk.TranslationRecognizer(speechConfig, audioConfig);

        recognizer.recognizeOnceAsync(
          (result) => {
            console.log(`Recognition result: ${result.text}`);
            let translation = "";
            if (result.translations && result.translations.get('en')) {
              translation = result.translations.get('en');
            }
            res.json({
              text: result.text,
              translation: translation || "No translation available"
            });
          },
          (err) => {
            console.error("Error recognizing speech:", err);
            res.status(500).send("Error recognizing speech");
          }
        );

      } catch (error) {
        console.error('Error processing audio file:', error);
        res.status(500).send('Error processing audio file');
      }
    })
    .save(wavFilePath);
});

app.listen(port, () => {
  console.log(`Server listening on port ${port}`);
});
