import { DataAPIClient } from "@datastax/astra-db-ts";
import { PuppeteerWebBaseLoader } from "langchain/document_loaders/web/puppeteer";
import OpenAI from "openai";
import { RecursiveCharacterTextSplitter } from "langchain/text_splitter";
import "dotenv/config";

type SimilarityMetric = "dot_product" | "cosine" | "euclidean";

const {
    ASTRA_DB_NAMESPACE,
    ASTRA_DB_COLLECTION,
    ASTRA_DB_API_ENDPOINT,
    ASTRA_DB_APPLICATION_TOKEN,
    OPENAI_API_KEY
} = process.env;

const openai = new OpenAI({ apiKey: OPENAI_API_KEY });

const crickData = [
    // 'https://www.cricbuzz.com/',
    // 'https://www.icc-cricket.com/rankings',
    // 'https://en.wikipedia.org/wiki/Indian_Premier_League',
    // 'https://en.wikipedia.org/wiki/SA20',
    // "https://en.wikipedia.org/wiki/Short_form_cricket"
    "https://en.wikipedia.org/wiki/Miss_Meyers"
    // 'https://en.wikipedia.org/wiki/Big_Bash_League'
];

const client = new DataAPIClient(ASTRA_DB_APPLICATION_TOKEN);
const db = client.db(ASTRA_DB_API_ENDPOINT, { namespace: ASTRA_DB_NAMESPACE });

const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1024,
    chunkOverlap: 100
});

const createCollectionIfNotExists = async (similarityMetric: SimilarityMetric = "dot_product") => {
    const existingCollections = await db.listCollections();
    if (!existingCollections.find(c => c.name === ASTRA_DB_COLLECTION)) {
        await db.createCollection(ASTRA_DB_COLLECTION, {
            vector: { dimension: 1536, metric: similarityMetric }
        });
        console.log(`Collection ${ASTRA_DB_COLLECTION} created.`);
    } else {
        console.log(`Collection ${ASTRA_DB_COLLECTION} already exists.`);
    }
};

const getEmbedding = async (text: string, retries = 3) => {
    for (let i = 0; i < retries; i++) {
        try {
            const embedding = await openai.embeddings.create({
                model: "text-embedding-3-small",
                input: text,
                encoding_format: "float"
            });
            return embedding.data[0].embedding;
        } catch (error: any) {
            if (error.code === 'insufficient_quota' || error.status === 429) {
                console.warn(`Rate limit exceeded. Retrying in ${(i + 1) * 3} seconds...`);
                await new Promise(resolve => setTimeout(resolve, (i + 1) * 3000));
            } else {
                throw error;
            }
        }
    }
    throw new Error("Failed to get embedding after retries.");
};

const scrapePage = async (url: string) => {
    const loader = new PuppeteerWebBaseLoader(url, {
        launchOptions: { headless: true },
        gotoOptions: { waitUntil: "domcontentloaded" },
        evaluate: async (page) => await page.evaluate(() => document.body.innerHTML)
    });

    try {
        const result = await loader.scrape();
        return result?.replace(/<[^>]*>?/gm, '');
    } catch (error) {
        console.error(`Error scraping ${url}:`, error);
        return null;
    }
};

const loadSampleData = async () => {

    console.log("started fx")

    const collection = await db.collection(ASTRA_DB_COLLECTION);

    console.log(collection,"collection created")

    for (const url of crickData) {
        const content = await scrapePage(url);
        if (!content) {
            console.warn(`Skipping ${url}, no content scraped.`);
            continue;
        }

        console.log(content,"content fetched")

        const chunks = await splitter.splitText(content);
        for (const chunk of chunks) {
            console.log(chunk,"chunk")
            try {
                const vector = await getEmbedding(chunk);
                const res = await collection.insertOne({ $vector: vector, text: chunk });
                console.log(res,"res");
            } catch (error) {
                console.error(`Error inserting data:`, error);
            }
        }
    }
};

createCollectionIfNotExists().then(() => loadSampleData());
