# SortSmart User Guide

## Purpose
SortSmart is a waste-image classification project that helps users identify the likely material category of one visible item. It recognizes six classes: cardboard, glass, metal, paper, plastic, and trash. The result is guidance only; it does not replace local disposal rules.

## Supported Categories
### Cardboard
Examples include clean shipping boxes and plain cardboard packaging. Wet, greasy, wax-coated, or food-contaminated cardboard may not be recyclable.

### Glass
Examples include glass bottles and jars. Lids should be removed when local rules require it. Broken glass, mirrors, and drinking glasses may need different disposal methods.

### Metal
Examples include empty food cans and beverage cans. Containers should be empty and reasonably clean.

### Paper
Examples include clean newspaper, office paper, and paper packaging. Food-soiled paper may not be accepted for recycling.

### Plastic
Examples include clean plastic bottles, tubs, and containers. Acceptance depends on local recycling rules and the type of plastic.

### Trash
This class covers items that do not match the other supported categories or cannot be safely identified from the image.

## How to Take a Useful Photo
Take a photo in good lighting with one main object visible. Use a simple background and keep the item fully in the frame. Avoid shadows, blur, clutter, or several objects in the same image.

## How to Interpret a Result
A SortSmart prediction is an estimate based on the image and its training data. It is not a municipal disposal guarantee. Users should check official local waste-sorting guidance before disposing of an item.

## Known Limitations
SortSmart can be uncertain when an object has multiple materials, labels, food residue, unusual packaging, poor lighting, or an unfamiliar appearance. Recycling rules also differ by municipality.

## Responsible Use
Do not use SortSmart as the only source for hazardous, medical, electronic, battery, chemical, or sharp waste. Follow official local guidance for those items.

## What SortSmart Can and Cannot Decide
SortSmart examines a photo and estimates which of its six training categories best matches the visible object. The categories describe broad material types, not every product or disposal situation. For example, a bottle may be recognized as glass or plastic, but the image alone cannot confirm whether the item is accepted in every local recycling program. A prediction should therefore be used as a starting point for checking official local rules.

The application is most useful when the object is clearly visible and mostly made from one material. It is less reliable for combined packaging, such as a paper cup with a plastic coating, a plastic package with a metal component, or a container with food still inside it. When materials cannot be separated safely, users should consult local waste-sorting guidance rather than guessing.

## Confidence and Uncertain Predictions
A classification model compares visual patterns in a new photo with patterns learned from training examples. A result can be uncertain when the object is small, partially blocked, damaged, dirty, shown in poor lighting, or photographed from an unusual angle. Background objects can also confuse the model.

If SortSmart gives a result that does not seem reasonable, the user should take another photo with better lighting and a simple background. If the result remains uncertain, the user should not rely on the prediction for disposal. The safer choice is to use an official municipal tool or contact the appropriate local waste service.

## Privacy and Appropriate Inputs
Users should photograph objects, not people. Photos should not include personal documents, addresses, faces, or private information. SortSmart does not need that information to provide a general material-category estimate.

The application should not be used to identify dangerous materials. Batteries, chemicals, medical waste, sharp objects, unknown liquids, and electronic equipment may create safety risks. These items must be handled through official collection programs or other approved disposal services.

## Example Use Case
A user takes a clear photo of an empty metal food can on a plain surface. SortSmart may classify the item as metal and explain that the result is general guidance. The user can then confirm local preparation and recycling instructions through an official municipal service. This is the intended workflow: model estimate first, official rule check second when needed.

## Source
Original project documentation created by the SortSmart team. Created: November 30, 2026.

## Document Metadata
- Source ID: sortsmart_user_guide
- Version: 1.0
- Intended use: Local retrieval for COMP258 Lab 4 only