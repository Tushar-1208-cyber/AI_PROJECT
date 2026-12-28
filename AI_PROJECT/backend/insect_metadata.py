"""Structured bilingual (English & Hindi) agricultural metadata for supported insect classes."""

from typing import Any, Dict, List, Optional

CLASS_NAMES: List[str] = [
    "Aphid",
    "Ladybug",
    "Caterpillar",
    "Beetle",
    "Grasshopper",
    "Spider",
    "Ant",
    "Bee",
    "Butterfly",
    "Moth",
]

# Carefully curated general agricultural guidance. Broad taxonomic groups
# (Beetle, Ant, Spider, Bee, Butterfly) note species-level variation rather
# than making universal claims, and no chemical dosages are invented.
INSECT_METADATA: Dict[str, Dict[str, Dict[str, Any]]] = {
    "Aphid": {
        "en": {
            "name": "Aphid",
            "scientific": "Aphidoidea",
            "family": "Aphididae (Superfamily Aphidoidea)",
            "habitat": "Undersides of leaves, tender shoots, stems, and buds across vegetables, grains, and fruit crops.",
            "harmful": "Yes - Harmful",
            "status_code": "harmful",
            "impact": "Sap-sucking pest; causes leaf curling, stunted growth, honeydew/sooty mold, and can vector plant viruses.",
            "recommendation": "Monitor undersides of new growth; rinse small colonies with water, encourage natural predators (ladybugs, lacewings), or consult a local agricultural extension officer before applying approved neem-based or insecticidal soap sprays.",
            "prevention": "Inspect seedlings before transplanting, avoid excessive nitrogen fertilization, remove heavily infested shoots, and maintain beneficial insect habitats.",
            "description": "Aphids are small, soft-bodied sap-sucking insects that cluster on young plant tissues and reproduce rapidly in warm conditions.",
        },
        "hi": {
            "name": "एफिड (माहू / चेपा)",
            "scientific": "Aphidoidea",
            "family": "एफिडिडे (Aphididae)",
            "habitat": "सब्जियों, अनाज और फल फसलों की कोमल टहनियों, कलियों और पत्तियों की निचली सतह पर।",
            "harmful": "हाँ - हानिकारक",
            "status_code": "harmful",
            "impact": "पौधों का रस चूसता है, जिससे पत्तियाँ मुड़ती हैं, वृद्धि रुकती है और पौधों के वायरस फैल सकते हैं।",
            "recommendation": "नई पत्तियों की नियमित जांच करें; शुरुआती अवस्था में पानी की धार से धोएं, लेडीबग जैसे मित्र कीटों को बढ़ावा दें, या स्थानीय कृषि विशेषज्ञ की सलाह से नीम आधारित छिड़काव करें।",
            "prevention": "रोपाई से पहले पौध की जांच करें, अत्यधिक नाइट्रोजन उर्वरक से बचें, और खेत के आसपास मित्र कीटों के लिए अनुकूल वातावरण रखें।",
            "description": "एफिड छोटे, मुलायम शरीर वाले रस-चूसक कीट हैं जो पौधों की कोमल शाखाओं पर समूह में रहते हैं और तेजी से बढ़ते हैं।",
        },
    },
    "Ladybug": {
        "en": {
            "name": "Ladybug (Ladybird Beetle)",
            "scientific": "Coccinellidae",
            "family": "Coccinellidae",
            "habitat": "Gardens, orchards, and crop fields where soft-bodied pests like aphids are present.",
            "harmful": "No - Beneficial",
            "status_code": "beneficial",
            "impact": "Beneficial predator; both adults and larvae feed heavily on aphids, scale insects, and mites.",
            "recommendation": "Protect and conserve—do not spray broad-spectrum insecticides when ladybugs are active in the field.",
            "prevention": "Encourage populations by planting flowering border strips (such as dill, marigold, or coriander) and minimizing unnecessary chemical sprays.",
            "description": "Ladybugs are dome-shaped, often brightly spotted beetles valued in integrated pest management for natural biological control.",
        },
        "hi": {
            "name": "लेडीबग (सोनपंखी भृंग)",
            "scientific": "Coccinellidae",
            "family": "कोक्सिनेलिडे (Coccinellidae)",
            "habitat": "बगीचों, फलों के बागों और खेतों में जहाँ एफिड जैसे छोटे कीट पाए जाते हैं।",
            "harmful": "नहीं - लाभकारी",
            "status_code": "beneficial",
            "impact": "लाभकारी मित्र कीट; इसके वयस्क और लार्वा दोनों एफिड, स्केल और माइट्स को खाकर फसल की रक्षा करते हैं।",
            "recommendation": "इनका संरक्षण करें—खेत में लेडीबग दिखने पर अनावश्यक रासायनिक कीटनाशकों का छिड़काव न करें।",
            "prevention": "खेत की मेड़ों पर गेंदा या धनिया जैसे फूल वाले पौधे लगाएं ताकि मित्र कीटों की संख्या बनी रहे।",
            "description": "लेडीबग गुंबद के आकार के धब्बेदार भृंग हैं जो प्राकृतिक कीट नियंत्रण में किसान के सबसे अच्छे मददगार होते हैं।",
        },
    },
    "Caterpillar": {
        "en": {
            "name": "Caterpillar",
            "scientific": "Lepidoptera (larval stage)",
            "family": "Various (Order Lepidoptera)",
            "habitat": "Crop foliage, stems, fruits, and soil surface depending on species.",
            "harmful": "Yes - Harmful (most crop-feeding species)",
            "status_code": "harmful",
            "impact": "Chewing pest; defoliates leaves, bores into stems or fruits, and can reduce yield if populations grow unchecked.",
            "recommendation": "Handpick visible larvae on small plots, use pheromone traps to monitor adult moths, or consult an agricultural advisor about targeted biological controls (such as Bacillus thuringiensis).",
            "prevention": "Practice crop rotation, clear post-harvest crop residue, and inspect leaves regularly for egg masses.",
            "description": "Caterpillars are the larval stage of moths and butterflies; many agricultural species chew leaves, buds, and fruits.",
        },
        "hi": {
            "name": "कैटरपिलर (इल्ली / सूंडी)",
            "scientific": "Lepidoptera (लार्वा अवस्था)",
            "family": "विविध (गण लेपिडोप्टेरा)",
            "habitat": "फसल की पत्तियों, तनों, फलों और मिट्टी की सतह के पास।",
            "harmful": "हाँ - हानिकारक (अधिकांश फसल-भक्षी प्रजातियाँ)",
            "status_code": "harmful",
            "impact": "पत्तियों को कुतरती है और तने या फलों में छेद करके उपज को नुकसान पहुंचाती है।",
            "recommendation": "छोटे क्षेत्र में दिखाई देने वाली इल्लियों को हाथ से हटाएं, फेरोमोन ट्रैप से निगरानी करें, या कृषि सलाहकार के मार्गदर्शन में जैविक नियंत्रण (जैसे Bt) अपनाएं।",
            "prevention": "फसल चक्र अपनाएं, कटाई के बाद अवशेष साफ करें, और पत्तियों पर अंडों के गुच्छों की नियमित जांच करें।",
            "description": "कैटरपिलर तितलियों और पतंगों की लार्वा अवस्था है; कई प्रजातियाँ फसलों की पत्तियों और फलों को खाती हैं।",
        },
    },
    "Beetle": {
        "en": {
            "name": "Beetle",
            "scientific": "Coleoptera",
            "family": "Various (Order Coleoptera)",
            "habitat": "Soil, foliage, bark, flowers, and stored grain across diverse ecosystems.",
            "harmful": "Variable - Species Dependent",
            "status_code": "variable",
            "impact": "Impact depends on species: ground and lady beetles are beneficial predators, whereas leaf beetles, weevils, and white grubs can damage crops.",
            "recommendation": "Confirm whether crop damage (chewed leaves, root feeding) is present before taking action; avoid treating beneficial predatory beetles.",
            "prevention": "Maintain field sanitation, rotate crops, and monitor both foliage and soil during early crop stages.",
            "description": "Beetles form a large insect order with hardened wing covers; agricultural impact varies widely between predatory and plant-feeding species.",
        },
        "hi": {
            "name": "भृंग (बीटल)",
            "scientific": "Coleoptera",
            "family": "विविध (गण कोलियोप्टेरा)",
            "habitat": "मिट्टी, पत्तियों, फूलों, तनों और भंडारित अनाज में।",
            "harmful": "प्रजाति पर निर्भर (लाभकारी या हानिकारक)",
            "status_code": "variable",
            "impact": "प्रभाव प्रजाति के अनुसार बदलता है: ग्राउंड बीटल और लेडीबग मित्र कीट हैं, जबकि लीफ बीटल और सफेद लट फसल को नुकसान पहुंचा सकते हैं।",
            "recommendation": "नियंत्रण से पहले देखें कि पत्तियों या जड़ों में वास्तविक नुकसान हो रहा है या नहीं; मित्र भृंगों को नुकसान न पहुंचाएं।",
            "prevention": "खेत की स्वच्छता रखें, फसल चक्र अपनाएं और शुरुआती अवस्था में निगरानी करें।",
            "description": "बीटल कठोर पंखों वाले कीटों का बड़ा समूह है, जिसमें लाभकारी शिकारी और फसल-भक्षी दोनों तरह की प्रजातियाँ शामिल हैं।",
        },
    },
    "Grasshopper": {
        "en": {
            "name": "Grasshopper",
            "scientific": "Caelifera",
            "family": "Acrididae and related families",
            "habitat": "Grassy field margins, pastures, cereal crops, and open agricultural land.",
            "harmful": "Yes - Harmful (at high density)",
            "status_code": "harmful",
            "impact": "Chewing insect that feeds on leaves and stems; large populations can cause significant defoliation in cereals and vegetables.",
            "recommendation": "Manage weedy field borders early, encourage natural bird and spider predators, and consult local agricultural extension services if swarming or heavy defoliation occurs.",
            "prevention": "Keep field margins mowed or managed, till infested egg-bed areas where appropriate, and monitor nymph populations early in the season.",
            "description": "Grasshoppers are strong-jumping insects with chewing mouthparts that feed primarily on grasses and leafy crops.",
        },
        "hi": {
            "name": "टिड्डा (ग्रासहॉपर)",
            "scientific": "Caelifera",
            "family": "एक्रीडिडे (Acrididae व संबंधित कुल)",
            "habitat": "खेतों की घास वाली मेड़ों, चरागाहों और अनाज की फसलों में।",
            "harmful": "हाँ - हानिकारक (अधिक संख्या में)",
            "status_code": "harmful",
            "impact": "पत्तियों और कोमल तनों को चबाकर खाता है; अधिक संख्या होने पर फसल को भारी नुकसान पहुंचा सकता है।",
            "recommendation": "खेत की मेड़ों पर खरपतवार नियंत्रित रखें, प्राकृतिक शिकारियों (पक्षियों आदि) को बढ़ावा दें और प्रकोप बढ़ने पर कृषि विभाग से सलाह लें।",
            "prevention": "मेड़ों की साफ-सफाई रखें और मौसम की शुरुआत में छोटे शिशु टिड्डों की निगरानी करें।",
            "description": "टिड्डे लंबी पिछली टांगों वाले कूदने वाले कीट हैं जो मुख्य रूप से घास और फसलों की पत्तियाँ खाते हैं।",
        },
    },
    "Spider": {
        "en": {
            "name": "Spider",
            "scientific": "Araneae",
            "family": "Various (Order Araneae)",
            "habitat": "Crop canopies, webs between stems, mulch, and soil surfaces.",
            "harmful": "No - Generally Beneficial",
            "status_code": "beneficial",
            "impact": "Predatory arachnid (not an insect) that feeds on crop pests such as aphids, flies, moths, and leafhoppers.",
            "recommendation": "Leave undisturbed—spiders provide free natural pest suppression in crop fields.",
            "prevention": "Avoid unnecessary broad-spectrum pesticide applications and preserve vegetative cover at field edges.",
            "description": "Spiders are eight-legged predatory arachnids commonly found in agricultural fields helping regulate pest populations.",
        },
        "hi": {
            "name": "मकड़ी",
            "scientific": "Araneae",
            "family": "विविध (गण एरेनी)",
            "habitat": "फसल की पत्तियों, तनों के बीच जाले में और मिट्टी की सतह पर।",
            "harmful": "नहीं - सामान्यतः लाभकारी",
            "status_code": "beneficial",
            "impact": "शिकारी जीव (कीट नहीं, अरैक्निड) जो एफिड, मक्खियों और पतंगों जैसे हानिकारक कीटों को खाती है।",
            "recommendation": "मकड़ियों को नुकसान न पहुंचाएं—ये खेत में प्राकृतिक रूप से हानिकारक कीटों को नियंत्रित करती हैं।",
            "prevention": "अनावश्यक व्यापक कीटनाशकों से बचें और खेत के किनारों पर प्राकृतिक आवरण बनाए रखें।",
            "description": "मकड़ियाँ आठ पैरों वाली शिकारी जीव हैं जो खेतों में कीटों की संख्या संतुलित रखने में मदद करती हैं।",
        },
    },
    "Ant": {
        "en": {
            "name": "Ant",
            "scientific": "Formicidae",
            "family": "Formicidae",
            "habitat": "Soil nests, plant stems, orchards, and areas near sap-sucking insects.",
            "harmful": "Variable - Often Indirectly Harmful",
            "status_code": "variable",
            "impact": "Some species prey on pests and aerate soil, while others protect aphids/mealybugs for honeydew or disturb seedlings.",
            "recommendation": "Check whether ants are tending aphids or scale insects on the crop; managing the sap-sucking pests often reduces ant activity.",
            "prevention": "Control honeydew-producing pests early and avoid disturbing beneficial soil-dwelling colonies unless crop damage is confirmed.",
            "description": "Ants are social insects whose agricultural role varies by species—ranging from soil aeration and predation to tending sap-sucking pests.",
        },
        "hi": {
            "name": "चींटी",
            "scientific": "Formicidae",
            "family": "फॉर्मिसिडे (Formicidae)",
            "habitat": "मिट्टी के बिलों, पौधों के तनों और रस-चूसक कीटों के आसपास।",
            "harmful": "प्रजाति पर निर्भर (प्रायः अप्रत्यक्ष रूप से हानिकारक)",
            "status_code": "variable",
            "impact": "कुछ चींटियाँ मिट्टी को भुरभुरा बनाती हैं और कीट खाती हैं, जबकि कई प्रजातियाँ मीठे स्राव (हनीड्यू) के लिए एफिड और मिलीबग की रक्षा करती हैं।",
            "recommendation": "जांचें कि चींटियाँ पौधों पर एफिड या मिलीबग को तो नहीं बढ़ा रही हैं; रस-चूसक कीटों का नियंत्रण करने से चींटियों की समस्या भी घटती है।",
            "prevention": "रस-चूसक कीटों को शुरुआती चरण में नियंत्रित करें।",
            "description": "चींटियाँ सामाजिक कीट हैं जिनकी भूमिका प्रजाति के अनुसार लाभकारी या अप्रत्यक्ष रूप से हानिकारक हो सकती है।",
        },
    },
    "Bee": {
        "en": {
            "name": "Bee",
            "scientific": "Anthophila (Superfamily Apoidea)",
            "family": "Apidae and related bee families",
            "habitat": "Flowering crops, orchards, wildflower margins, and hives.",
            "harmful": "No - Essential Pollinator",
            "status_code": "beneficial",
            "impact": "Crucial pollinator for fruits, vegetables, oilseeds, and pulses; directly improves fruit set and crop yield.",
            "recommendation": "Protect bees strictly—never spray insecticides during crop flowering or when bees are foraging.",
            "prevention": "If pest treatment is unavoidable, consult an agronomist for bee-safe options and apply only outside foraging hours (late evening) when flowers are closed.",
            "description": "Bees are vital agricultural pollinators responsible for fertilizing flowering crops and boosting harvest quality.",
        },
        "hi": {
            "name": "मधुमक्खी",
            "scientific": "Anthophila (अधिपरिवार एपोइडिया)",
            "family": "एपिडे (Apidae व संबंधित कुल)",
            "habitat": "फूलों वाली फसलों, फलों के बागों और खेतों के आसपास।",
            "harmful": "नहीं - अत्यंत लाभकारी परागणकर्ता",
            "status_code": "beneficial",
            "impact": "फलों, सब्जियों और तिलहन फसलों में परागण (Pollination) कर उत्पादन और गुणवत्ता बढ़ाती है।",
            "recommendation": "मधुमक्खियों की पूरी सुरक्षा करें—फूल आने के समय या जब मधुमक्खियाँ खेत में हों, तब कीटनाशक छिड़काव न करें।",
            "prevention": "यदि किसी कीट का उपचार जरूरी हो, तो कृषि विशेषज्ञ की सलाह से केवल शाम के समय सुरक्षित उपाय अपनाएं।",
            "description": "मधुमक्खियाँ खेती के लिए अत्यंत महत्वपूर्ण परागणकर्ता हैं जो फसलों की पैदावार बढ़ाने में अहम भूमिका निभाती हैं।",
        },
    },
    "Butterfly": {
        "en": {
            "name": "Butterfly",
            "scientific": "Rhopalocera (Order Lepidoptera)",
            "family": "Various (Papilionidae, Pieridae, Nymphalidae, etc.)",
            "habitat": "Sunny fields, flowering borders, gardens, and host plants.",
            "harmful": "Variable - Adults Pollinate, Some Larvae Feed on Crops",
            "status_code": "variable",
            "impact": "Adult butterflies help pollinate flowers, though caterpillars of certain species (e.g., cabbage white) can feed on crop leaves.",
            "recommendation": "Do not target adult butterflies; monitor host crop leaves for eggs or caterpillars if pest species are common locally.",
            "prevention": "Use fine insect netting on vulnerable brassica nurseries and inspect leaves regularly during peak season.",
            "description": "Butterflies are day-flying insects that feed on nectar as adults and contribute to pollination, while certain larvae feed on foliage.",
        },
        "hi": {
            "name": "तितली",
            "scientific": "Rhopalocera (गण लेपिडोप्टेरा)",
            "family": "विविध (पैपिलियोनिडे, पियरिडे आदि)",
            "habitat": "धूप वाले खेतों, फूलों की मेड़ों और बगीचों में।",
            "harmful": "प्रजाति पर निर्भर (वयस्क परागणकर्ता, कुछ लार्वा हानिकारक)",
            "status_code": "variable",
            "impact": "वयस्क तितलियाँ परागण में मदद करती हैं, लेकिन कुछ प्रजातियों के कैटरपिलर (जैसे गोभी की सुंडी) पत्तियाँ खा सकते हैं।",
            "recommendation": "वयस्क तितलियों को नुकसान न पहुंचाएं; केवल संवेदनशील फसलों की पत्तियों पर अंडों या इल्लियों की निगरानी करें।",
            "prevention": "नर्सरी में महीन कीट जाली का उपयोग करें और समय-समय पर पत्तियों की जांच करें।",
            "description": "तितलियाँ दिन में उड़ने वाले कीट हैं जो फूलों का रस पीती हैं और परागण में सहायक होती हैं।",
        },
    },
    "Moth": {
        "en": {
            "name": "Moth",
            "scientific": "Heterocera (Order Lepidoptera)",
            "family": "Various (Noctuidae, Crambidae, etc.)",
            "habitat": "Crop canopies at dusk/night, sheltered foliage, and storage areas.",
            "harmful": "Variable - Many Agricultural Pest Larvae",
            "status_code": "variable",
            "impact": "Adult moths mainly pollinate or lay eggs, while larvae of agricultural moth species (armyworms, bollworms, stem borers) can cause major crop damage.",
            "recommendation": "Use pheromone or light traps to monitor moth flights and inspect crops for early larval feeding before deciding on control measures.",
            "prevention": "Practice timely sowing, crop rotation, and field sanitation to disrupt moth breeding cycles.",
            "description": "Moths are mostly nocturnal Lepidoptera; while adults are harmless nectar feeders, several species produce crop-damaging caterpillars.",
        },
        "hi": {
            "name": "पतंगा (मॉथ)",
            "scientific": "Heterocera (गण लेपिडोप्टेरा)",
            "family": "विविध (नोक्टुइडे आदि)",
            "habitat": "शाम या रात के समय फसल की पत्तियों, तनों और भंडारण क्षेत्रों में।",
            "harmful": "प्रजाति पर निर्भर (कई प्रजातियों के लार्वा हानिकारक)",
            "status_code": "variable",
            "impact": "वयस्क पतंगे अंडे देते हैं, और कई कृषि प्रजातियों के लार्वा (जैसे तना छेदक, फल छेदक) फसल को भारी नुकसान पहुंचाते हैं।",
            "recommendation": "निगरानी के लिए फेरोमोन या लाइट ट्रैप का उपयोग करें और शुरुआती लार्वा दिखने पर कृषि सलाहकार से संपर्क करें।",
            "prevention": "समय पर बुवाई, फसल चक्र और खेत की सफाई अपनाकर पतंगों के जीवन चक्र को रोकें।",
            "description": "पतंगे मुख्यतः रात में सक्रिय कीट हैं; कई कृषि पतंगों की इल्लियाँ फसलों के लिए प्रमुख कीट होती हैं।",
        },
    },
}


def get_insect_metadata(class_name: str, lang: str = "en", crop: Optional[str] = None, plant_part: Optional[str] = None) -> Dict[str, Any]:
    """Return structured metadata for a given insect class in the requested language."""
    lang_key = "hi" if lang == "hi" else "en"
    entry = INSECT_METADATA.get(class_name)
    if not entry:
        if lang_key == "hi":
            return {
                "name": class_name,
                "scientific": "N/A",
                "family": "N/A",
                "habitat": "N/A",
                "harmful": "अज्ञात",
                "status_code": "unknown",
                "impact": "इस वर्ग के लिए सत्यापित कृषि जानकारी उपलब्ध नहीं है।",
                "recommendation": "सटीक पहचान और प्रबंधन के लिए स्थानीय कृषि विशेषज्ञ से परामर्श करें।",
                "prevention": "फसल की नियमित निगरानी करें।",
                "description": f"{class_name} के रूप में वर्गीकृत।",
            }
        return {
            "name": class_name,
            "scientific": "N/A",
            "family": "N/A",
            "habitat": "N/A",
            "harmful": "Unknown",
            "status_code": "unknown",
            "impact": "No verified agricultural metadata is available for this class.",
            "recommendation": "Consult a local agricultural extension officer for accurate identification and management.",
            "prevention": "Monitor the crop regularly.",
            "description": f"Classified as {class_name}.",
        }

    data = dict(entry[lang_key])
    # Append non-fabricating crop-context note if user supplied crop/plant_part
    if crop:
        clean_crop = crop.strip()
        clean_part = plant_part.strip() if plant_part else ""
        if lang_key == "hi":
            ctx_note = f" (चयनित संदर्भ: फसल - {clean_crop}" + (f", भाग - {clean_part}" if clean_part else "") + "। फसल-विशिष्ट उपचार से पहले स्थानीय कृषि सलाह लें।)"
        else:
            ctx_note = f" (Selected context: Crop - {clean_crop}" + (f", Affected part - {clean_part}" if clean_part else "") + ". Confirm crop-specific thresholds with local agricultural extension guidance.)"
        data["recommendation"] = f"{data['recommendation']}{ctx_note}"
    return data
